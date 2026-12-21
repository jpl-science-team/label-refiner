#!/usr/bin/env python3
"""Empirical failure-condition analysis of the UNCHANGED Label Refiner baseline.

EAGLE (Pools A+B): baseline OBBs vs human OBBs with exact polygon IoU -> error types + association with
image-condition descriptors (Spearman rho and failure rate in low vs high tertile).
COWC (Pool C): no human geometry exists, so only the Label Refiner's own review flags (fallback /
corrected / low-similarity) and physical-plausibility violations are related to conditions.
Grayscale (no chroma) and intensity clipping (pixels at sensor limits) are measured separately.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reclaim_io import load_pool_tiles, load_manifest
from agent.tools.segmentation import yolo8_to_obb
from agent.tools.geometry import plausibility
from agent.diagnosis.descriptors import image_condition
from evaluation.metrics import object_errors

OUT = ROOT / "reports/failure_analysis"; OUT.mkdir(parents=True, exist_ok=True)
GSD = {"eagle25": 0.25, "cowc15": 0.15, "cowc30": 0.30, "cowc60": 0.60}
COND = ["is_grayscale", "clip_hi_frac", "clip_lo_frac", "high_key", "local_contrast", "dynamic_range", "shadow_ratio", "neighbor_density", "bg_texture"]

def load(t):
    d = ROOT / "datasets/baseline/label_refiner_outputs" / t["ds"]
    lines = [l for l in (d / "labels" / f"{t['tile_id']}.txt").read_text().split("\n") if l.strip()]
    rep = sorted([r for r in csv.DictReader(open(d / "refinement_report.csv")) if r["image"] == t["tile_id"] + ".png"], key=lambda r: int(r["box"]))
    return [yolo8_to_obb([float(v) for v in l.split()[1:9]], t["size"], t["size"]) for l in lines], rep

def main():
    pool = {r["tile_id"]: r["pool"] for r in load_manifest()["tiles"]}
    rows = []
    for t in load_pool_tiles():
        d = ROOT / "datasets/baseline/label_refiner_outputs" / t["ds"]
        if not (d / "refinement_report.csv").exists():
            continue
        img = cv2.imread(t["img"]); g = GSD[t["ds"]]; car = 4.5 / g
        obbs, rep = load(t)
        for i, (pt, ob) in enumerate(zip(t["points"], obbs)):
            c = image_condition(img, pt, car, [p for k, p in enumerate(t["points"]) if k != i])
            pl = plausibility(ob, g)
            r = {"tile_id": t["tile_id"], "ds": t["ds"], "pool": pool[t["tile_id"]], "obj": i, "source": rep[i]["source"],
                 "low_similarity": int(rep[i]["low_similarity"]), "implausible": int(not pl["plausible"]), "L_m": pl["L_m"], "W_m": pl["W_m"], **c}
            if t["reference_kind"] == "human_obb":
                e = object_errors(ob, t["gt"][i], g)
                r.update(iou=e["iou"], orient_deg=e["orient_deg"], dW_m=e["dW_m"], dL_m=e["dL_m"], center_m=e["center_m"],
                         err_orientation=int(e["orient_deg"] > 20), err_width_over=int(e["dW_m"] > 0.4), err_length=int(abs(e["dL_m"]) > 0.8),
                         err_leakage=int(pl["L_m"] > 6.5 or pl["W_m"] > 2.6), fail07=int(e["iou"] < 0.7), fail05=int(e["iou"] < 0.5))
            r["flagged"] = int(r["source"] in ("fallback", "corrected") or r["low_similarity"])
            rows.append(r)
    with open(OUT / "per_object.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    summ = {"n_objects": len(rows)}
    # ---- per-dataset baseline outcome + tile-level rejection proxy ---------------------------
    for ds in GSD:
        R = [r for r in rows if r["ds"] == ds]
        if not R:
            continue
        tiles = defaultdict(list)
        for r in R:
            tiles[r["tile_id"]].append(r)
        s = {"n": len(R), "n_tiles": len(tiles), "source_counts": {k: sum(r["source"] == k for r in R) for k in ("sam", "fallback", "corrected")},
             "low_similarity": sum(r["low_similarity"] for r in R), "implausible": sum(r["implausible"] for r in R),
             "flagged_objects": sum(r["flagged"] for r in R), "tiles_flagged_rejection_proxy": sum(any(r["flagged"] for r in v) for v in tiles.values()),
             "tiles_flagged_or_implausible": sum(any(r["flagged"] or r["implausible"] for r in v) for v in tiles.values()),
             "grayscale_frac": float(np.mean([r["is_grayscale"] for r in R])), "clip_hi_mean": float(np.mean([r["clip_hi_frac"] for r in R])),
             "clip_any_gt5pct_frac": float(np.mean([(r["clip_hi_frac"] + r["clip_lo_frac"]) > 0.05 for r in R]))}
        if "iou" in R[0]:
            ious = np.array([r["iou"] for r in R])
            s.update(mean_iou=float(ious.mean()), frac_iou_ge_07=float((ious >= 0.7).mean()), frac_iou_ge_05=float((ious >= 0.5).mean()),
                     tiles_all_ge_07=sum(all(r["iou"] >= 0.7 for r in v) for v in tiles.values()),
                     error_types={k: sum(r[k] for r in R) for k in ("err_orientation", "err_width_over", "err_length", "err_leakage")},
                     median_dW_m=float(np.median([r["dW_m"] for r in R])), median_dL_m=float(np.median([r["dL_m"] for r in R])))
        summ[ds] = s
    # ---- condition associations ------------------------------------------------------------
    assoc = {}
    E = [r for r in rows if "iou" in r]
    for target, data in (("EAGLE_fail07", E), ("COWC_flagged_or_implausible", [r for r in rows if r["ds"].startswith("cowc")])):
        if not data:
            continue
        y = np.array([r["fail07"] if target.startswith("EAGLE") else (r["flagged"] or r["implausible"]) for r in data], float)
        a = {}
        for c in COND:
            x = np.array([r[c] for r in data], float)
            if np.std(x) < 1e-9:
                a[c] = {"note": "constant in this data (no association testable)", "value": float(x[0])}; continue
            rho, p = spearmanr(x, y)
            lo, hi = np.quantile(x, [1 / 3, 2 / 3])
            a[c] = {"spearman_rho": float(rho), "p": float(p), "fail_rate_low_tertile": float(y[x <= lo].mean()) if np.any(x <= lo) else None,
                    "fail_rate_high_tertile": float(y[x >= hi].mean()) if np.any(x >= hi) else None}
        assoc[target] = {"n": len(data), "base_rate": float(y.mean()), "by_condition": a}
    summ["associations"] = assoc
    if E:
        cowc = [r for r in rows if r["ds"].startswith("cowc")]
        summ["grayscale_vs_clipping_note"] = {
            "EAGLE_grayscale_frac": float(np.mean([r["is_grayscale"] for r in E])),
            "COWC_grayscale_frac": float(np.mean([r["is_grayscale"] for r in cowc])) if cowc else None,
            "COWC_clipping_gt5pct_frac": float(np.mean([(r["clip_hi_frac"] + r["clip_lo_frac"]) > 0.05 for r in cowc])) if cowc else None}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    # ---- representative examples (worst EAGLE IoU) -----------------------------------------
    from evaluation.metrics import obb_corners
    tiles = {t["tile_id"]: t for t in load_pool_tiles()}
    worst = sorted(E, key=lambda r: r["iou"])[:8]
    crops = []
    for r in worst:
        t = tiles[r["tile_id"]]; img = cv2.imread(t["img"]); ob = load(t)[0][r["obj"]]; gt = t["gt"][r["obj"]]
        cv2.polylines(img, [np.round(obb_corners(gt)).astype(np.int32)], True, (255, 160, 0), 1)
        cv2.polylines(img, [np.round(obb_corners(ob)).astype(np.int32)], True, (0, 0, 255), 1)
        x, y = int(t["points"][r["obj"]][0]), int(t["points"][r["obj"]][1]); h = 24
        pad = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT)
        c = cv2.resize(pad[y:y + 2 * h, x:x + 2 * h], (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.putText(c, f"IoU {r['iou']:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        crops.append(c)
    if crops:
        cv2.imwrite(str(OUT / "worst_examples_red_baseline_orange_human.png"), np.hstack(crops))
    print(json.dumps({k: v for k, v in summ.items() if k != "associations"}, indent=1)[:4000])

if __name__ == "__main__":
    main()
