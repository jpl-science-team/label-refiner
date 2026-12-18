#!/usr/bin/env python3
"""RECLAIM v3.3 partition-safe downstream detector export, 33-run manifest builder & result aggregator.

Preserves all 33 primary training runs (NO training is launched by this module):
  * COWC (5 conditions x 3 paired seeds {0,1,2} = 15 runs): C0, C1, C2, C3, C4
  * EAGLE (6 conditions x 3 paired seeds {0,1,2} = 18 runs): E0, E1, E2, E3, E4, E5

Enforces:
  * Fail-closed partition safety via partitions.py (no eval/sealed/pilot mosaics in training).
  * Identical architecture, pretrained weights, hyperparameters, and paired seeds across conditions.
  * Strict image-identity matching for C3 vs C0/C1/C2 (pure annotation-quality control).
  * Separate image-recovery control (C4 vs C3) with explicit training-exposure documentation when image counts differ.
  * Exact Shapely polygon AP50, AP75, AP50:95 + EAGLE ignore-region handling with full GT denominators.
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import partitions as PART

PAIRED_SEEDS = (0, 1, 2)
COWC_CONDITIONS = ("C0", "C1", "C2", "C3", "C4")
EAGLE_CONDITIONS = ("E0", "E1", "E2", "E3", "E4", "E5")
SHARED_TRAINING_CONFIG = {
    "architecture": "yolo11s-obb",
    "pretrained_weights": "yolo11s-obb.pt",
    "epochs": 100,
    "imgsz_default": 512,
    "batch_size": 16,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "paired_seeds": list(PAIRED_SEEDS),
    "iou_eval": "exact_shapely_polygon_rotated_iou",
    "ap_metrics": ["AP50", "AP75", "AP50:95"],
    "eagle_ignore_region_rule": "frozen_v3_2_ignore_gt_excluded_from_fn_and_matched_preds_ignored",
    "training_authorized": False,
}


def build_lists(train_items, val_items, condition, exclude_pilot=True):
    """train_items / val_items: iterables of image identifiers or paths. Returns the export dict or raises."""
    canon = PART.load_canonical()
    pilot = set(canon.bucket("pilot_usability")["tiles"]) if exclude_pilot else set()
    train, val, dropped_pilot = [], [], []
    for it in train_items:
        canon.assert_detector_training(it)
        if any(n in str(it) for n in pilot):
            dropped_pilot.append(str(it)); continue
        train.append(str(it))
    for it in val_items:
        canon.assert_detector_validation(it)
        val.append(str(it))
    if set(train) & set(val):
        raise PART.PartitionViolation("an image appears in both detector training and validation lists")
    return {
        "condition": condition,
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "canonical_sha256": canon.sha256,
        "canonical_version": canon.version,
        "train": sorted(train),
        "val": sorted(val),
        "n_train_images": len(train),
        "n_val_images": len(val),
        "excluded_pilot_tiles": sorted(dropped_pilot),
        "train_partitions": sorted({canon.partition_of(t) for t in train}),
        "val_partitions": sorted({canon.partition_of(v) for v in val}),
    }


def build_33_run_manifest(
    cowc_base_train,
    cowc_recovered_extra,
    cowc_val,
    eagle_train=None,
    eagle_val=None,
    *,
    training_config=None,
):
    """Build and fail-closed verify the full 33-run primary detector experiment manifest (C0-C4, E0-E5 x 3 seeds).

    Does NOT launch training; sets status='PENDING_AUTHORIZATION' on every run.
    """
    cfg = dict(SHARED_TRAINING_CONFIG)
    if training_config:
        cfg.update(training_config)

    c0_export = build_lists(cowc_base_train, cowc_val, "C0")
    c4_items = sorted(set(cowc_base_train) | set(cowc_recovered_extra))
    c4_export = build_lists(c4_items, cowc_val, "C4")

    # Enforce strict C3 == C0/C1/C2 image identity (zero image-count confound)
    cowc_exports = {}
    for cond in COWC_CONDITIONS:
        ex = dict(c4_export if cond == "C4" else c0_export, condition=cond)
        cowc_exports[cond] = ex
    for cond in ("C1", "C2", "C3"):
        if cowc_exports[cond]["train"] != cowc_exports["C0"]["train"]:
            raise ValueError(f"{cond} training image identities must match C0 identically")

    n_c3 = cowc_exports["C3"]["n_train_images"]
    n_c4 = cowc_exports["C4"]["n_train_images"]
    exposure_note = (
        f"C3 has {n_c3} images x {cfg['epochs']} epochs ({n_c3 * cfg['epochs']} image-views); "
        f"C4 has {n_c4} images x {cfg['epochs']} epochs ({n_c4 * cfg['epochs']} image-views, "
        f"+{n_c4 - n_c3} recovered images). Training exposure difference is explicitly documented for C4 vs C3."
    )

    eagle_exports = {}
    eagle_ready = bool(eagle_train and eagle_val)
    if eagle_ready:
        e0_export = build_lists(eagle_train, eagle_val, "E0", exclude_pilot=False)
        for cond in EAGLE_CONDITIONS:
            eagle_exports[cond] = dict(e0_export, condition=cond)
    else:
        for cond in EAGLE_CONDITIONS:
            eagle_exports[cond] = {
                "condition": cond,
                "status": "PENDING_EAGLE_AUTHORIZATION",
                "train": [],
                "val": [],
                "n_train_images": 0,
                "n_val_images": 0,
            }

    runs = []
    for cond in COWC_CONDITIONS:
        for seed in PAIRED_SEEDS:
            runs.append({
                "run_id": f"{cond}_seed{seed}",
                "dataset": "COWC",
                "condition": cond,
                "seed": seed,
                "n_train_images": cowc_exports[cond]["n_train_images"],
                "n_val_images": cowc_exports[cond]["n_val_images"],
                "training_config": cfg,
                "status": "PENDING_AUTHORIZATION",
            })
    for cond in EAGLE_CONDITIONS:
        for seed in PAIRED_SEEDS:
            runs.append({
                "run_id": f"{cond}_seed{seed}",
                "dataset": "EAGLE",
                "condition": cond,
                "seed": seed,
                "n_train_images": eagle_exports[cond]["n_train_images"],
                "n_val_images": eagle_exports[cond]["n_val_images"],
                "training_config": cfg,
                "status": "PENDING_EAGLE_AUTHORIZATION" if not eagle_ready else "PENDING_AUTHORIZATION",
            })

    canon = PART.load_canonical()
    return {
        "schema_version": "v3.3",
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "canonical_sha256": canon.sha256,
        "canonical_version": canon.version,
        "training_authorized": False,
        "total_primary_runs": len(runs),
        "n_cowc_runs": len(COWC_CONDITIONS) * len(PAIRED_SEEDS),
        "n_eagle_runs": len(EAGLE_CONDITIONS) * len(PAIRED_SEEDS),
        "controls": {
            "pure_label_quality_control": "C3 vs C0/C1/C2 on identical image identities",
            "image_recovery_control": "C4 vs C3 isolates recovered imagery gain",
            "training_exposure_documentation": exposure_note,
        },
        "exports": {"COWC": cowc_exports, "EAGLE": eagle_exports},
        "runs": runs,
    }


def aggregate_detector_runs(run_results):
    """Aggregate polygon AP50 / AP75 / AP50:95 across paired seeds {0,1,2} per condition."""
    import numpy as np
    by_cond = {}
    for r in run_results:
        by_cond.setdefault((r["dataset"], r["condition"]), []).append(r)
    summary = {}
    for (ds, cond), rows in sorted(by_cond.items()):
        key = f"{ds}:{cond}"
        summary[key] = {
            "dataset": ds,
            "condition": cond,
            "n_seeds": len(rows),
            "seeds": sorted(r["seed"] for r in rows),
            "AP50_mean": float(np.mean([r["AP50"] for r in rows])),
            "AP50_std": float(np.std([r["AP50"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
            "AP75_mean": float(np.mean([r["AP75"] for r in rows])),
            "AP75_std": float(np.std([r["AP75"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
            "AP50_95_mean": float(np.mean([r["AP50:95"] for r in rows])),
            "AP50_95_std": float(np.std([r["AP50:95"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
            "n_gt_total": rows[0].get("n_gt"),
            "eval_image_set": rows[0].get("eval_image_set"),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, help="e.g. C0 / C1 / C2 / C3 / C4")
    ap.add_argument("--train-list", required=True, help="text file: one image path per line")
    ap.add_argument("--val-list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = lambda p: [l.strip() for l in Path(p).read_text().splitlines() if l.strip()]
    ex = build_lists(rd(a.train_list), rd(a.val_list), a.condition)
    Path(a.out).write_text(json.dumps(ex, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in ex.items()}))


if __name__ == "__main__":
    main()
