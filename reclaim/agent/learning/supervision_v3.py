"""RECLAIM v3: derive supervision from ONE real-human decision record (shared by the GUI policy update and the
evaluation harness, so full-vector and partial supervision are replayed from the IDENTICAL log).

Full-vector supervision (complete geometry known for the object): IoU of EVERY generated candidate vs the final
human geometry (approve_candidate -> the approved candidate's OBB; keep_original -> the original OBB;
manual_correction -> the corrected OBB). Human cost charged = t_decide_ms + t_edit_ms (= active_ms).
Partial (binary) supervision: only the outcome of the ONE proposed candidate (IoU(proposed, final) >= tau), plus
keep_original success when the human kept the original. Human cost charged = t_decide_ms only (the binary judgment;
the geometry-editing time of a correction is NOT spent in a binary-only protocol).
mark_duplicate / not_vehicle / quarantine / add_missing give no repair-ranking supervision.
"""
from evaluation.metrics import poly_iou

TAU = 0.70
RANKING_DECISIONS = ("approve_candidate", "keep_original", "manual_correction")

def final_geometry(rec):
    d = rec["decision"]
    if d == "approve_candidate":
        return rec["candidates"]["obbs"][rec["candidates"]["actions"].index(rec["approved_action"])]
    if d == "keep_original":
        return rec["original_obb"]
    if d == "manual_correction":
        return rec["final_obb"]
    return None

def full_vector(rec):
    g = final_geometry(rec)
    if g is None or not rec.get("candidates"):
        return None
    return [poly_iou(o, g) for o in rec["candidates"]["obbs"]]

def partial_labels(rec, tau=TAU):
    """-> list of (action_index, success)"""
    g = final_geometry(rec)
    if g is None or not rec.get("candidates"):
        return []
    c = rec["candidates"]; top = c["actions"].index(c["proposed_action"])
    out = [(top, poly_iou(c["obbs"][top], g) >= tau)]
    if rec["decision"] == "keep_original":
        ko = c["actions"].index("keep_original")
        if ko != top:
            out.append((ko, True))
    return out

def cost_ms(rec, regime):
    t = rec.get("timing") or {}
    if regime == "full":
        return float(t.get("active_ms", 0.0))
    return float(t.get("t_decide_ms", t.get("active_ms", 0.0)))
