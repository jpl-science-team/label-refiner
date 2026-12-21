#!/usr/bin/env python3
"""RECLAIM v3.3 resolution study manifest, physical GSD degradation & comparative analysis.

Maintains 4 strictly separate experimental factors:
  1. Physical ground sampling distance (GSD): 15, 30, 60 cm — ONLY where native_gsd_cm <= target_gsd_cm.
     Upsampling is FORBIDDEN and NEVER claimed to create physical information.
  2. Computational detector input resolution: [256, 384, 480, 512, 544, 640, 768, 1024] px.
  3. Training annotation condition: C0-C4 (COWC), E0-E5 (EAGLE).
  4. Dataset and geographic domain.

Prepares comparative analysis scaffolding for all 5 testable research questions (not predetermined conclusions):
  RQ1: Do RECLAIM-trained detectors improve localization at identical physical GSD?
  RQ2: Do they retain detection performance at coarser physical resolutions (30 cm, 60 cm)?
  RQ3: Do they change sensitivity to computational detector input size (256..1024 px)?
  RQ4: Do they generalize more effectively to expert-annotated EAGLE imagery?
  RQ5: Do they benefit from recovered difficult imagery (C4 vs C3) beyond annotation geometry alone?
"""
import json, time
from pathlib import Path
import cv2
import numpy as np
import partitions as PART

PHYSICAL_GSD_CM = (15, 30, 60)
COMPUTATIONAL_INPUT_SIZES_PX = (256, 384, 480, 512, 544, 640, 768, 1024)


def degrade_tile_to_gsd(img, obbs, native_gsd_cm, target_gsd_cm):
    """Anti-aliased physical GSD downsampling (cv2.INTER_AREA) with proportional OBB coordinate transform.

    Fails closed if target_gsd_cm < native_gsd_cm (upsampling never creates physical information).
    """
    if float(target_gsd_cm) < float(native_gsd_cm) - 1e-6:
        raise ValueError(
            f"Physical upsampling forbidden: target_gsd_cm={target_gsd_cm} < native_gsd_cm={native_gsd_cm}. "
            "Upsampling does not create physical information."
        )
    scale = float(native_gsd_cm) / float(target_gsd_cm)
    if abs(scale - 1.0) < 1e-6:
        return img.copy(), [list(o) for o in obbs], 1.0
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    degraded = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    sx, sy = nw / float(w), nh / float(h)
    # Isotropic scaling preserves orientation angle theta
    scaled_obbs = [[o[0] * sx, o[1] * sy, o[2] * sx, o[3] * sy, o[4]] for o in obbs]
    return degraded, scaled_obbs, scale


def build_resolution_manifest(conditions=("C0", "C1", "C2", "C3", "C4"), domains=None):
    """Build reproducible resolution-study manifest separating physical GSD vs computational input size."""
    canon = PART.load_canonical()
    if domains is None:
        domains = [
            {"dataset": "COWC", "domain": "cowc_dev_val_vaihingen", "native_gsd_cm": 15.0},
            {"dataset": "COWC", "domain": "cowc_reference_utah", "native_gsd_cm": 15.0},
            {"dataset": "EAGLE", "domain": "eagle_dev_validation", "native_gsd_cm": 25.0},
        ]
    grid = []
    for d in domains:
        nat = float(d["native_gsd_cm"])
        eligible_gsd = [g for g in PHYSICAL_GSD_CM if nat <= g + 1e-6]
        for cond in conditions:
            for gsd in eligible_gsd:
                for imgsz in COMPUTATIONAL_INPUT_SIZES_PX:
                    grid.append({
                        "dataset": d["dataset"],
                        "domain": d["domain"],
                        "native_gsd_cm": nat,
                        "physical_gsd_cm": gsd,
                        "computational_input_px": imgsz,
                        "condition": cond,
                        "resampling_operator": "native" if abs(nat - gsd) < 1e-6 else "cv2.INTER_AREA_downsampling",
                        "upsampling_forbidden": True,
                        "eval_metric": "exact_shapely_polygon_AP50_AP75_AP50_95",
                        "status": "PENDING_DETECTOR_TRAINING",
                    })
    return {
        "schema_version": "v3.3",
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "canonical_sha256": canon.sha256,
        "physical_gsd_cm": list(PHYSICAL_GSD_CM),
        "computational_input_sizes_px": list(COMPUTATIONAL_INPUT_SIZES_PX),
        "upsampling_claim_policy": "Never claim upsampling creates physical information; physical GSD degradation only when native_gsd_cm <= target_gsd_cm.",
        "n_grid_cells": len(grid),
        "grid": grid,
    }


def compare_resolution_results(eval_rows):
    """Comparative analysis scaffolding for the 5 testable resolution research questions.

    eval_rows: list of dicts with keys dataset, domain, condition, physical_gsd_cm, computational_input_px,
    AP50, AP75, AP50:95, checkpoint, eval_image_set.
    """
    if not eval_rows:
        return {
            "status": "awaiting_authorized_detector_runs",
            "research_questions": {
                "RQ1_localization_same_gsd": "unavailable (no detector runs yet)",
                "RQ2_coarser_gsd_retention": "unavailable (no detector runs yet)",
                "RQ3_computational_size_sensitivity": "unavailable (no detector runs yet)",
                "RQ4_eagle_generalization": "unavailable (no detector runs yet)",
                "RQ5_recovered_imagery_C4_vs_C3": "unavailable (no detector runs yet)",
            },
        }
    by_key = {}
    for r in eval_rows:
        k = (r["dataset"], r["domain"], r["condition"], r["physical_gsd_cm"], r["computational_input_px"])
        by_key.setdefault(k, []).append(r)

    def mean_metric(cond, gsd=None, imgsz=None, dataset=None, metric="AP75"):
        vals = [
            r[metric] for r in eval_rows
            if r["condition"] == cond
            and (gsd is None or r["physical_gsd_cm"] == gsd)
            and (imgsz is None or r["computational_input_px"] == imgsz)
            and (dataset is None or r["dataset"] == dataset)
        ]
        return float(np.mean(vals)) if vals else None

    c3_15 = mean_metric("C3", gsd=15, imgsz=512, dataset="COWC", metric="AP75")
    c0_15 = mean_metric("C0", gsd=15, imgsz=512, dataset="COWC", metric="AP75")
    c4_15 = mean_metric("C4", gsd=15, imgsz=512, dataset="COWC", metric="AP75")
    c3_60 = mean_metric("C3", gsd=60, imgsz=512, dataset="COWC", metric="AP50")
    c0_60 = mean_metric("C0", gsd=60, imgsz=512, dataset="COWC", metric="AP50")
    return {
        "status": "computed",
        "n_rows": len(eval_rows),
        "research_questions": {
            "RQ1_localization_same_gsd_C3_minus_C0_AP75": (c3_15 - c0_15) if (c3_15 is not None and c0_15 is not None) else None,
            "RQ2_coarser_60cm_retention_C3_minus_C0_AP50": (c3_60 - c0_60) if (c3_60 is not None and c0_60 is not None) else None,
            "RQ3_computational_size_sensitivity": {
                str(sz): {"C0_AP50": mean_metric("C0", imgsz=sz, metric="AP50"), "C3_AP50": mean_metric("C3", imgsz=sz, metric="AP50")}
                for sz in COMPUTATIONAL_INPUT_SIZES_PX
            },
            "RQ4_eagle_generalization_AP50": {
                c: mean_metric(c, dataset="EAGLE", metric="AP50") for c in ("C0", "C3", "C4", "E0", "E1", "E5")
            },
            "RQ5_recovered_imagery_C4_minus_C3_AP75": (c4_15 - c3_15) if (c4_15 is not None and c3_15 is not None) else None,
        },
    }
