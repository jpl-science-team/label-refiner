"""RECLAIM v3/v3.2 complete-image annotation quality & polygon AP evaluation.

Evaluates the WHOLE label set of an image (not only matched objects) via one-to-one Hungarian matching on
exact Shapely polygon rotated IoU (evaluation.metrics.match; NO ProbIoU anywhere).

Explicit v3.2 evaluation endpoints:
  1. complete_tile_recovery: I(tp == n_ref and fp == 0 and fn_missing == 0 and duplicates == 0) at iou_thr (0.50;
     strict 0.70 also reported). Aggregate = fraction of evaluated tiles completely recovered.
  2. annotation_coverage: tp / n_ref (recall over all reference vehicles; 1.0 when n_ref == 0).
  3. incorrect_acceptance:
     - decision-level (incorrect_acceptance_from_decisions): among human accept decisions (approve_candidate,
       keep_original), fraction whose accepted box has poly_iou(final_obb, ref_obb) < tau (primary 0.70, secondary 0.50)
       or matches a non-vehicle/duplicate in reference.
     - label-set-level (incorrect_acceptance_label_rate): fp / n_pred = 1 - precision.
  4. missing_annotations: fn_missing = |unmatched_ref|, missing_rate = fn_missing / n_ref (= 1 - annotation_coverage).
  5. duplicate_annotations: duplicates = |{i in unmatched_pred : max_j poly_iou(pred_i, matched_ref_j) >= iou_thr / 2}|,
     duplicate_rate = duplicates / n_pred.

Primary detector localization metrics (v3.2): exact-polygon AP50, AP75, and AP50:95 (0.50:0.05:0.95),
VOC all-point interpolation, all GT in denominator, greedy confidence-descending matching.
"""
import numpy as np
from evaluation.metrics import match, poly_iou

PRIMARY_DETECTOR_METRICS = ("AP50", "AP75", "AP50:95")
AP_IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * k, 2) for k in range(10))


def complete_image_metrics(preds, refs, iou_thr=0.5, strict_thr=0.7):
    preds, refs = list(preds), list(refs)
    pairs, up, ur = match(preds, refs, iou_thr)
    tp = len(pairs)
    dup = sum(1 for i in up if any(poly_iou(preds[i], refs[j]) >= iou_thr / 2 for _, j, _ in pairs))
    p = tp / len(preds) if preds else (1.0 if not refs else 0.0)
    r = tp / len(refs) if refs else 1.0
    ious = [q for _, _, q in pairs]
    recovered = bool(tp == len(refs) and len(up) == 0 and len(ur) == 0 and dup == 0)
    if strict_thr == iou_thr:
        recovered_strict = recovered
    else:
        sp, sup, sur = match(preds, refs, strict_thr)
        sdup = sum(1 for i in sup if any(poly_iou(preds[i], refs[j]) >= strict_thr / 2 for _, j, _ in sp))
        recovered_strict = bool(len(sp) == len(refs) and len(sup) == 0 and len(sur) == 0 and sdup == 0)
    return {
        "n_pred": len(preds),
        "n_ref": len(refs),
        "tp": tp,
        "fp": len(up),
        "fn_missing": len(ur),
        "duplicates": dup,
        "precision": p,
        "recall": r,
        "f1": (2 * p * r / (p + r)) if (p + r) > 0 else 0.0,
        "matched_mean_iou": float(np.mean(ious)) if ious else None,
        "matched_frac_ge_0.7": float(np.mean([q >= 0.7 for q in ious])) if ious else None,
        # Explicit v3.2 endpoint fields
        "complete_tile_recovery": recovered,
        "complete_tile_recovery_strict": recovered_strict,
        "annotation_coverage": r,
        "missing_rate": (len(ur) / len(refs)) if refs else 0.0,
        "duplicate_rate": (dup / len(preds)) if preds else 0.0,
        "incorrect_acceptance_label_rate": (len(up) / len(preds)) if preds else 0.0,
    }


def aggregate(per_image):
    per_image = list(per_image)
    tp = sum(m["tp"] for m in per_image)
    npred = sum(m["n_pred"] for m in per_image)
    nref = sum(m["n_ref"] for m in per_image)
    fp = sum(m["fp"] for m in per_image)
    fn = sum(m["fn_missing"] for m in per_image)
    dup = sum(m["duplicates"] for m in per_image)
    p = tp / npred if npred else 0.0
    r = tp / nref if nref else 0.0
    s = sum(m["matched_mean_iou"] * m["tp"] for m in per_image if m["matched_mean_iou"] is not None)
    n_img = len(per_image)
    rec_n = sum(1 for m in per_image if m.get("complete_tile_recovery"))
    rec_s = sum(1 for m in per_image if m.get("complete_tile_recovery_strict"))
    return {
        "images": n_img,
        "n_pred": npred,
        "n_ref": nref,
        "tp": tp,
        "fp": fp,
        "fn_missing": fn,
        "duplicates": dup,
        "precision": p,
        "recall": r,
        "f1": (2 * p * r / (p + r)) if (p + r) > 0 else 0.0,
        "matched_mean_iou": (s / tp) if tp else None,
        # Explicit v3.2 endpoint aggregates
        "complete_tile_recovery_count": rec_n,
        "complete_tile_recovery_rate": (rec_n / n_img) if n_img else 0.0,
        "complete_tile_recovery_strict_rate": (rec_s / n_img) if n_img else 0.0,
        "annotation_coverage": r,
        "missing_rate": (fn / nref) if nref else 0.0,
        "duplicate_rate": (dup / npred) if npred else 0.0,
        "incorrect_acceptance_label_rate": (fp / npred) if npred else 0.0,
    }


def incorrect_acceptance_from_decisions(records, ref_by_key, iou_thr=0.70, secondary_thr=0.50):
    """Decision-level incorrect acceptance among human accept decisions (approve_candidate, keep_original).

    ref_by_key maps (tile_id, obj) -> reference OBB [cx,cy,L,W,th] or None (if reference marked non-vehicle/duplicate).
    """
    accepts = [r for r in records if r.get("decision") in ("approve_candidate", "keep_original")]
    n_acc = 0
    bad_primary = 0
    bad_secondary = 0
    for r in accepts:
        key = (r["tile_id"], r["obj"])
        if key not in ref_by_key:
            continue
        n_acc += 1
        ref = ref_by_key[key]
        pred = r.get("final_obb")
        if ref is None or pred is None:
            bad_primary += 1
            bad_secondary += 1
        else:
            q = poly_iou(pred, ref)
            if q < iou_thr:
                bad_primary += 1
            if q < secondary_thr:
                bad_secondary += 1
    return {
        "n_accepted_evaluated": n_acc,
        "incorrect_acceptances_primary": bad_primary,
        "incorrect_acceptance_rate_primary": (bad_primary / n_acc) if n_acc else 0.0,
        "primary_iou_thr": iou_thr,
        "incorrect_acceptances_secondary": bad_secondary,
        "incorrect_acceptance_rate_secondary": (bad_secondary / n_acc) if n_acc else 0.0,
        "secondary_iou_thr": secondary_thr,
    }


def _voc_all_point_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def polygon_ap(preds_by_img, refs_by_img, iou_thr=0.50):
    """Dataset-level rotated AP using exact Shapely polygon IoU, greedy conf-descending matching, VOC all-point AP.

    preds_by_img: dict[img_id -> list of (obb, conf)]
    refs_by_img:  dict[img_id -> list of obb]
    """
    n_gt = sum(len(v) for v in refs_by_img.values())
    if n_gt == 0:
        return 0.0
    all_preds = []
    for img_id, plist in preds_by_img.items():
        for obb, conf in plist:
            all_preds.append((float(conf), img_id, obb))
    all_preds.sort(key=lambda x: -x[0])
    if not all_preds:
        return 0.0
    matched = {img_id: [False] * len(refs) for img_id, refs in refs_by_img.items()}
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)
    for k, (_, img_id, p_obb) in enumerate(all_preds):
        refs = refs_by_img.get(img_id, [])
        best_iou, best_j = -1.0, -1
        for j, r_obb in enumerate(refs):
            if matched[img_id][j]:
                continue
            q = poly_iou(p_obb, r_obb)
            if q > best_iou:
                best_iou, best_j = q, j
        if best_j >= 0 and best_iou >= iou_thr:
            matched[img_id][best_j] = True
            tp[k] = 1.0
        else:
            fp[k] = 1.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    return _voc_all_point_ap(rec, prec)


def detector_polygon_ap_suite(preds_by_img, refs_by_img):
    """Primary detector localization metric suite: exact-polygon AP50, AP75, and AP50:95."""
    by_thr = {f"{t:.2f}": polygon_ap(preds_by_img, refs_by_img, iou_thr=t) for t in AP_IOU_THRESHOLDS}
    return {
        "AP50": by_thr["0.50"],
        "AP75": by_thr["0.75"],
        "AP50:95": float(np.mean(list(by_thr.values()))),
        "by_threshold": by_thr,
        "iou_definition": "exact Shapely polygon rotated IoU (no ProbIoU)",
        "ap_definition": "VOC all-point interpolation, all GT in denominator, greedy conf-descending matching",
    }


def point_level_completeness_metrics(pred_obbs, cowc_dots, gate_px=22.5):
    """Objective point-level completeness/coverage/missing/duplicate audit against ground-truth COWC dots.

    Strictly independent of human approval labels (approve_candidate / keep_original are NEVER treated as proof
    of geometric correctness; geometric quality requires independent reference OBBs via complete_image_metrics).
    """
    from scipy.optimize import linear_sum_assignment
    preds = list(pred_obbs)
    dots = list(cowc_dots)
    if not preds or not dots:
        return {
            "n_pred": len(preds), "n_dots": len(dots), "matched": 0,
            "missing_dots": len(dots), "unmatched_preds": len(preds), "duplicate_preds": 0,
            "point_coverage": (1.0 if not dots else 0.0), "missing_rate": (0.0 if not dots else 1.0),
        }
    D = np.array([[float(np.hypot(p[0] - d[0], p[1] - d[1])) for d in dots] for p in preds], dtype=np.float64)
    ri, ci = linear_sum_assignment(D)
    pairs = [(i, j, float(D[i, j])) for i, j in zip(ri, ci) if D[i, j] <= gate_px]
    mp = {i for i, _, _ in pairs}
    mj = {j for _, j, _ in pairs}
    up = [i for i in range(len(preds)) if i not in mp]
    dup = sum(1 for i in up if any(D[i, j] <= gate_px for j in mj))
    return {
        "n_pred": len(preds),
        "n_dots": len(dots),
        "matched": len(pairs),
        "missing_dots": len(dots) - len(pairs),
        "unmatched_preds": len(up),
        "duplicate_preds": dup,
        "point_coverage": len(pairs) / len(dots),
        "missing_rate": (len(dots) - len(pairs)) / len(dots),
        "duplicate_rate": dup / len(preds),
        "gate_px": float(gate_px),
    }


def filter_raw_vs_lr_objects(objects):
    """Return actual unmodified VS Label Refiner outputs (including unmatched original predictions)
    while strictly excluding reconstructed placeholders (lr_dropped_placeholder / fallback)."""
    out = []
    for o in objects:
        bs = (o or {}).get("baseline_source") or ""
        if bs in ("lr_dropped_placeholder", "fallback"):
            continue
        if o.get("original_obb") is not None:
            out.append(o)
    return out


def detailed_geometry_summary(pred_obbs, ref_obbs, gsd_m=0.15):
    """Detailed matched-object geometric quality metrics using exact Shapely polygon rotated IoU
    and 180-degree symmetric orientation error (never conceals missing predictions — use alongside complete_image_metrics)."""
    from evaluation.metrics import object_errors
    if not pred_obbs or not ref_obbs:
        return {
            "n_matched_objects": 0,
            "mean_iou": None, "median_iou": None,
            "frac_iou_ge_0.50": None, "frac_iou_ge_0.70": None,
            "center_err_px": None, "center_err_m": None,
            "length_err_px": None, "length_err_m": None,
            "width_err_px": None, "width_err_m": None,
            "orientation_err_deg": None,
        }
    errs = [object_errors(p, r, gsd_m=gsd_m) for p, r in zip(pred_obbs, ref_obbs)]
    ious = np.array([e["iou"] for e in errs], dtype=np.float64)
    c_px = np.array([abs(e["center_px"]) for e in errs], dtype=np.float64)
    l_px = np.array([abs(e["dL_px"]) for e in errs], dtype=np.float64)
    w_px = np.array([abs(e["dW_px"]) for e in errs], dtype=np.float64)
    o_deg = np.array([abs(e["orient_deg"]) for e in errs], dtype=np.float64)
    return {
        "n_matched_objects": int(len(errs)),
        "mean_iou": float(ious.mean()),
        "median_iou": float(np.median(ious)),
        "frac_iou_ge_0.50": float((ious >= 0.50).mean()),
        "frac_iou_ge_0.70": float((ious >= 0.70).mean()),
        "center_err_px": float(c_px.mean()),
        "center_err_m": float(c_px.mean() * gsd_m) if gsd_m else None,
        "length_err_px": float(l_px.mean()),
        "length_err_m": float(l_px.mean() * gsd_m) if gsd_m else None,
        "width_err_px": float(w_px.mean()),
        "width_err_m": float(w_px.mean() * gsd_m) if gsd_m else None,
        "orientation_err_deg": float(o_deg.mean()),
    }


def previously_discarded_recovery(baseline_tile_metrics, method_tile_metrics):
    """Count and percentage of previously discarded/failed tiles (where baseline failed complete-tile recovery)
    that are recovered by the candidate method."""
    common = sorted(set(baseline_tile_metrics) & set(method_tile_metrics))
    discarded = [t for t in common if not baseline_tile_metrics[t].get("complete_tile_recovery")]
    recovered = [t for t in discarded if method_tile_metrics[t].get("complete_tile_recovery")]
    recovered_strict = [t for t in discarded if method_tile_metrics[t].get("complete_tile_recovery_strict")]
    n_disc = len(discarded)
    return {
        "n_total_tiles": len(common),
        "n_previously_discarded": n_disc,
        "n_recovered_at_0.50": len(recovered),
        "pct_recovered_at_0.50": (100.0 * len(recovered) / n_disc) if n_disc else None,
        "n_recovered_at_0.70": len(recovered_strict),
        "pct_recovered_at_0.70": (100.0 * len(recovered_strict) / n_disc) if n_disc else None,
        "recovered_tile_ids": recovered,
    }
