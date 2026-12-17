"""RECLAIM v3 complete-image annotation quality (point 14): evaluate the WHOLE label set of an image, not only
matched objects. One-to-one Hungarian matching on exact polygon rotated IoU (evaluation.metrics.match).
  TP = matched pairs (IoU >= thr); FN = reference vehicles without a match (missing vehicles);
  FP = unmatched predicted boxes; duplicates = FP boxes overlapping an already matched reference by >= thr/2.
"""
import numpy as np
from evaluation.metrics import match, poly_iou

def complete_image_metrics(preds, refs, iou_thr=0.5):
    preds, refs = list(preds), list(refs)
    pairs, up, ur = match(preds, refs, iou_thr)
    tp = len(pairs)
    dup = sum(1 for i in up if any(poly_iou(preds[i], refs[j]) >= iou_thr / 2 for _, j, _ in pairs))
    p = tp / len(preds) if preds else (1.0 if not refs else 0.0)
    r = tp / len(refs) if refs else 1.0
    ious = [q for _, _, q in pairs]
    return {"n_pred": len(preds), "n_ref": len(refs), "tp": tp, "fp": len(up), "fn_missing": len(ur), "duplicates": dup,
            "precision": p, "recall": r, "f1": (2 * p * r / (p + r)) if (p + r) > 0 else 0.0,
            "matched_mean_iou": float(np.mean(ious)) if ious else None,
            "matched_frac_ge_0.7": float(np.mean([q >= 0.7 for q in ious])) if ious else None}

def aggregate(per_image):
    tp = sum(m["tp"] for m in per_image); npred = sum(m["n_pred"] for m in per_image); nref = sum(m["n_ref"] for m in per_image)
    p = tp / npred if npred else 0.0; r = tp / nref if nref else 0.0
    s = sum(m["matched_mean_iou"] * m["tp"] for m in per_image if m["matched_mean_iou"] is not None)
    return {"images": len(per_image), "n_pred": npred, "n_ref": nref, "tp": tp, "fp": sum(m["fp"] for m in per_image),
            "fn_missing": sum(m["fn_missing"] for m in per_image), "duplicates": sum(m["duplicates"] for m in per_image),
            "precision": p, "recall": r, "f1": (2 * p * r / (p + r)) if (p + r) > 0 else 0.0,
            "matched_mean_iou": (s / tp) if tp else None}
