"""Independent annotation evaluation for RECLAIM.

Primary localization metric: EXACT polygon rotated IoU computed with Shapely. No ProbIoU anywhere.
OBB convention: (cx, cy, L, W, theta) in original image pixels, L >= W, theta = long-axis direction (rad).
"""
import math
import numpy as np
from shapely.geometry import Polygon
from scipy.optimize import linear_sum_assignment

def obb_corners(obb):
    cx, cy, L, W, th = map(float, obb)
    c, s = math.cos(th), math.sin(th)
    ux, uy, vx, vy = c * L / 2, s * L / 2, -s * W / 2, c * W / 2
    return np.array([[cx + ux + vx, cy + uy + vy], [cx - ux + vx, cy - uy + vy],
                     [cx - ux - vx, cy - uy - vy], [cx + ux - vx, cy + uy - vy]])

def poly_iou(a, b):
    """Exact rotated IoU of two OBBs via Shapely polygon intersection."""
    pa, pb = Polygon(obb_corners(a)), Polygon(obb_corners(b))
    if not pa.is_valid or not pb.is_valid or pa.area <= 0 or pb.area <= 0:
        return 0.0
    inter = pa.intersection(pb).area
    union = pa.area + pb.area - inter
    return float(inter / union) if union > 0 else 0.0

def axial_angle_err_deg(a, b):
    d = (float(a) - float(b)) % math.pi
    return math.degrees(min(d, math.pi - d))

def object_errors(pred, ref, gsd_m=None):
    ce = math.hypot(pred[0] - ref[0], pred[1] - ref[1])
    out = {"iou": poly_iou(pred, ref), "center_px": ce, "dL_px": pred[2] - ref[2], "dW_px": pred[3] - ref[3],
           "orient_deg": axial_angle_err_deg(pred[4], ref[4])}
    if gsd_m:
        out.update(center_m=ce * gsd_m, dL_m=out["dL_px"] * gsd_m, dW_m=out["dW_px"] * gsd_m)
    return out

def match(preds, refs, iou_thr=0.5):
    """One-to-one Hungarian matching on exact polygon IoU. Returns (pairs, unmatched_pred, unmatched_ref)."""
    if not preds or not refs:
        return [], list(range(len(preds))), list(range(len(refs)))
    M = np.array([[poly_iou(p, r) for r in refs] for p in preds])
    ri, ci = linear_sum_assignment(-M)
    pairs = [(i, j, float(M[i, j])) for i, j in zip(ri, ci) if M[i, j] >= iou_thr]
    mp = {i for i, _, _ in pairs}; mr = {j for _, j, _ in pairs}
    return pairs, [i for i in range(len(preds)) if i not in mp], [j for j in range(len(refs)) if j not in mr]

def image_metrics(preds, refs, iou_thr=0.5):
    """Complete-detection-style metrics for one image: precision, recall, missing, duplicates."""
    pairs, up, ur = match(preds, refs, iou_thr)
    tp = len(pairs)
    # a duplicate = an unmatched prediction overlapping an already-matched reference by >= iou_thr/2
    dup = sum(1 for i in up if any(poly_iou(preds[i], refs[j]) >= iou_thr / 2 for _, j, _ in pairs))
    return {"tp": tp, "fp": len(up), "fn": len(ur), "duplicates": dup,
            "precision": tp / len(preds) if preds else (1.0 if not refs else 0.0),
            "recall": tp / len(refs) if refs else 1.0}

def paired_summary(final_boxes, refs, gsd_m=None):
    """Per-object paired evaluation when every reference has exactly one corresponding annotation slot.
    final_boxes[i] may be None (unresolved / quarantined / dropped) -> IoU 0 and counted as missing."""
    rows = []
    for b, r in zip(final_boxes, refs):
        if b is None:
            rows.append({"iou": 0.0, "missing": 1})
        else:
            e = object_errors(b, r, gsd_m); e["missing"] = 0; rows.append(e)
    n = len(rows)
    ious = np.array([r["iou"] for r in rows]) if rows else np.zeros(0)
    have = [r for r in rows if not r["missing"]]
    agg = lambda k: float(np.mean([abs(r[k]) for r in have])) if have else float("nan")
    return {"n": n, "mean_iou": float(ious.mean()) if n else float("nan"),
            "frac_iou_ge_0.5": float((ious >= 0.5).mean()) if n else float("nan"),
            "frac_iou_ge_0.7": float((ious >= 0.7).mean()) if n else float("nan"),
            "valid_coverage": len(have) / n if n else float("nan"), "missing_rate": 1 - len(have) / n if n else float("nan"),
            "center_px": agg("center_px"), "abs_dL_px": agg("dL_px"), "abs_dW_px": agg("dW_px"), "orient_deg": agg("orient_deg"),
            "center_m": agg("center_m") if gsd_m else None}

def image_recovered(final_boxes, refs, unresolved_flags=None, thr=0.5):
    """An image counts as recovered ONLY if every reference object has a final annotation with IoU >= thr
    and no object was left unresolved, quarantined or silently dropped."""
    if unresolved_flags and any(unresolved_flags):
        return False
    if len(final_boxes) != len(refs):
        return False
    return all(b is not None and poly_iou(b, r) >= thr for b, r in zip(final_boxes, refs))
