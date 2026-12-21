#!/usr/bin/env python3
"""RECLAIM v2 Step 2 audit (run BEFORE any v2 result is collected).

(a) SAM colour format: the original Label Refiner (scripts/refine_labels.py L464/L476) and RECLAIM v1 pass the
    cv2.imread BGR array straight to SamPredictor.set_image, whose default image_format is 'RGB', so R and B are
    swapped for colour imagery (grayscale COWC is unaffected: B=G=R). We measure the impact on the Label Refiner's
    own two-pass box (unchanged functions, EAGLE settings) on all authorized EAGLE vehicles (Pools A+B, 462),
    BGR-as-is vs RGB, against the human OBBs (exact Shapely polygon IoU).
(b) Pixel-convention bias of mask -> minAreaRect fitting (contour points are pixel centres) for RECLAIM
    fit_minarearect and the Label Refiner's mask_to_yolo_obb, measured by rasterizing the human OBBs.
(c) Corner order of the Label Refiner's 8-value OBB export (x-sort tl/tr/br/bl) - polygon validity over angles.
Outputs experiments/results_v2/audit_color_coords.json
"""
import json, math, sys, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
torch.set_num_threads(8)
from shapely.geometry import Polygon
from reclaim_io import load_pool_tiles, load_manifest, canon
from agent.tools.segmentation import SamBackend, LabelRefinerAdapter, import_label_refiner, yolo8_to_obb
from agent.tools import geometry as G
from evaluation.metrics import poly_iou, obb_corners

def summ(v):
    v = np.array(v, float)
    return {"n": int(len(v)), "mean_iou": float(v.mean()), "frac_ge_0.5": float((v >= 0.5).mean()), "frac_ge_0.7": float((v >= 0.7).mean())}

def center_sampled_mask(obb, shape):
    """Exact pixel-centre sampling: pixel (x, y) covers [x-.5, x+.5] and is ON iff its centre lies inside the OBB
    polygon (so the mask area equals the polygon area in expectation; cv2.fillPoly with rounded corners would
    include boundary pixels and inflate the mask by ~1 px)."""
    import shapely
    H, W = shape[:2]
    P = Polygon(obb_corners(obb))
    x0, y0, x1, y1 = [int(v) for v in (max(0, np.floor(P.bounds[0])), max(0, np.floor(P.bounds[1])), min(W - 1, np.ceil(P.bounds[2])), min(H - 1, np.ceil(P.bounds[3])))]
    m = np.zeros((H, W), bool)
    if x1 < x0 or y1 < y0:
        return m
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    m[y0:y1 + 1, x0:x1 + 1] = shapely.contains_xy(P, xx.ravel().astype(float), yy.ravel().astype(float)).reshape(xx.shape)
    return m

def pixel_bias(tiles):
    lr = import_label_refiner(); lr.CAR_LENGTH = 21
    rows = {"reclaim_fit_minarearect": [], "fit_minarearect_plus1_option": [], "label_refiner_mask_to_yolo_obb": [], "fit_pca_v1_plus1": [], "fit_pca_v2": []}
    for t in tiles:
        H = W = t["size"]
        for g in t["gt"]:
            m = center_sampled_mask(g, (H, W))
            if m.sum() < 10:
                continue
            G.LEGACY_PCA_PLUS_ONE = True; pca1 = G.fit_pca(m)
            G.LEGACY_PCA_PLUS_ONE = False; pca2 = G.fit_pca(m)
            for key, ob in (("reclaim_fit_minarearect", G.fit_minarearect(m)),
                            ("fit_minarearect_plus1_option", G.fit_minarearect(m, pixel_edge=True)),
                            ("fit_pca_v1_plus1", pca1), ("fit_pca_v2", pca2)):
                if ob is not None:
                    rows[key].append((ob[2] - g[2], ob[3] - g[3], poly_iou(ob, g)))
            v = lr.mask_to_yolo_obb(m, W, H)
            if v is not None:
                ob = yolo8_to_obb(v, W, H); rows["label_refiner_mask_to_yolo_obb"].append((ob[2] - g[2], ob[3] - g[3], poly_iou(ob, g)))
    return {k: {"n": len(v), "mean_dL_px": float(np.mean([r[0] for r in v])), "mean_dW_px": float(np.mean([r[1] for r in v])),
                "mean_iou_vs_rasterized_source": float(np.mean([r[2] for r in v]))} for k, v in rows.items() if v}

def corner_order():
    lr = import_label_refiner()
    bad, n = 0, 0; worst = []
    for deg in np.arange(-90, 90, 0.5):
        for (L, Wd) in ((18, 7.5), (30, 14), (8, 3.5)):
            rect = ((100.3, 100.7), (L, Wd), float(deg))
            v = lr.rect_to_obb(rect, 512, 512)
            P = np.array(v).reshape(4, 2) * 512
            ok = Polygon(P).is_valid and abs(Polygon(P).area - L * Wd) < 1e-2 * L * Wd
            n += 1; bad += (not ok)
            if not ok and len(worst) < 5:
                worst.append({"angle_deg": float(deg), "L": L, "W": Wd})
    return {"tested": n, "invalid_or_bowtie": bad, "examples": worst}

def main():
    man = load_manifest(); pool = {t["tile_id"]: t["pool"] for t in man["tiles"]}
    tiles = [t for t in load_pool_tiles(("eagle25",)) if pool[t["tile_id"]] in ("A_agent_feedback", "B_independent_validation")]
    out = {"pixel_bias": pixel_bias(tiles), "pixel_bias_note": "human OBBs rasterized by pixel-centre sampling, then re-fitted; dL/dW = fitted - source (px)",
           "label_refiner_corner_order": corner_order()}
    if "--bias-only" in sys.argv:
        print(json.dumps(out, indent=1)); return
    print(json.dumps(out, indent=1), flush=True)
    res = {}
    for color in ("bgr_legacy", "rgb"):
        sam = SamBackend(color=color)
        ad = LabelRefinerAdapter(sam, car_length_px=21, box_half_px=7, center_on_point=True)
        ious, per = [], {}
        t0 = time.time()
        for t in tiles:
            img = cv2.imread(t["img"]); h, w = img.shape[:2]
            sam.set((t["tile_id"], "original"), img)
            for i, (p, g) in enumerate(zip(t["points"], t["gt"])):
                ob = ad.two_pass(p[0], p[1], w, h)
                q = poly_iou(ob, g) if ob is not None else 0.0
                ious.append(q); per[f"{t['tile_id']}#{i}"] = {"iou": q, "rejected": ob is None, "pool": pool[t["tile_id"]]}
        res[color] = {"all": summ(ious), "runtime_s": round(time.time() - t0, 1), "encoder_calls": sam.encoder_calls,
                      "rejected": int(sum(v["rejected"] for v in per.values())),
                      "by_pool": {pp: summ([v["iou"] for v in per.values() if v["pool"] == pp]) for pp in ("A_agent_feedback", "B_independent_validation")},
                      "per_object": per}
        print(color, json.dumps(res[color]["all"]), res[color]["runtime_s"], flush=True)
    a = res["bgr_legacy"]["per_object"]; b = res["rgb"]["per_object"]
    d = np.array([b[k]["iou"] - a[k]["iou"] for k in a])
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    out["sam_color"] = {"bgr_legacy": {k: v for k, v in res["bgr_legacy"].items() if k != "per_object"},
                        "rgb": {k: v for k, v in res["rgb"].items() if k != "per_object"},
                        "delta_rgb_minus_bgr": {"mean_iou": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                                "n_changed_gt_0.01": int((np.abs(d) > 0.01).sum()), "n_better": int((d > 0.01).sum()), "n_worse": int((d < -0.01).sum()),
                                                "flip_to_ge_0.7": int(sum(b[k]["iou"] >= 0.7 > a[k]["iou"] for k in a)),
                                                "flip_to_lt_0.7": int(sum(a[k]["iou"] >= 0.7 > b[k]["iou"] for k in a))},
                        "note": "Object-level bootstrap (2000). Two-pass box from the UNCHANGED Label Refiner functions, EAGLE CLI settings, original view."}
    (ROOT / "experiments/results_v2").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "experiments/results_v2/audit_color_coords.json", "w"), indent=1)
    print(json.dumps(out["sam_color"]["delta_rgb_minus_bgr"]))

if __name__ == "__main__":
    main()
