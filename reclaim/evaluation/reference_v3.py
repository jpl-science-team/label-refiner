"""RECLAIM v3.3 point-free independent reference reconstruction & deterministic 1-to-1 point association.

Fixes the integration mismatch between:
  * Blinded point-free GUI logs (which store independent reference boxes as 'add_independent_ref' tile
    records, plus optional revisions via 'object' records with 'supersedes', plus optional post-overlay
    audit additions/revisions), and
  * Offline evaluation (which must generate repair candidates strictly from original COWC/EAGLE points,
    original imagery, and Label Refiner outputs, and NEVER let independent reference geometry influence
    candidate generation, diagnostics, ranking, or acquisition).

Frozen association thresholds (frozen in manifests/reclaim_v3_3_freeze.json BEFORE examining formal results):
  * Physical center-distance gate: 3.375 m (= 22.5 px at COWC 15 cm/px; 13.5 px at EAGLE 25 cm/px), OR
  * Point containment inside the reference OBB polygon expanded by 2.0 px boundary tolerance.
  * Deterministic one-to-one assignment via scipy.optimize.linear_sum_assignment on Euclidean center distance
    (with deterministic tie-breaking by (orig_obj_idx, ref_id)).
"""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, Polygon
from evaluation.metrics import obb_corners

# Frozen v3.3 point-to-reference association constants (never tuned on formal evaluation results)
ASSOCIATION_GATE_M = 3.375          # 22.5 px at 0.15 m/px (COWC), 13.5 px at 0.25 m/px (EAGLE)
CONTAINMENT_BUFFER_PX = 2.0         # boundary tolerance for point-in-OBB check
INFEASIBLE_COST = 1e9


def reconstruct_tile_references(records):
    """Reconstruct final independent reference label sets per tile from append-only logs.

    Respects revisions and superseded annotations (ZERO duplicate counting of revised independent boxes),
    and preserves pre-overlay vs post-overlay audit phase tags.

    Returns {tile_id: {
        "active_refs": [{"ref_id", "obb", "annotation_phase", "overlay_visible_at_draw",
                         "point_source", "initial_seq", "latest_seq", "revision_count", "orig_obj"}],
        "excluded_refs": [...],
        "pre_overlay_count": int,
        "post_overlay_count": int,
        "overlay_ever_shown": bool,
        "complete": bool,
        "city": str, "source_image": str, "imaging_condition": str, "partition": str,
        "objects": {orig_obj: obb|None},   # legacy-compatible view for object-indexed records only
        "added": [obb, ...],               # active independent/added OBBs (deduplicated after revisions!)
    }}
    """
    tiles = {}

    for r in records:
        tid = r["tile_id"]
        t = tiles.setdefault(tid, {
            "_by_ref_id": {},
            "_seq_to_ref_id": {},
            "_obj_to_ref_id": {},
            "overlay_ever_shown": False,
            "complete": False,
            "city": r.get("city"),
            "source_image": r.get("source_image"),
            "imaging_condition": r.get("imaging_condition"),
            "partition": r.get("partition"),
            "tile_name": r.get("tile_name"),
        })
        seq = r["seq"]
        kind = r["kind"]
        dec = r["decision"]

        if kind == "event" and dec == "point_overlay_shown":
            t["overlay_ever_shown"] = True
            continue
        if kind == "tile" and dec == "complete_tile":
            t["complete"] = True
            if r.get("overlay_ever_shown"):
                t["overlay_ever_shown"] = True
            continue

        if kind == "tile" and dec in ("add_independent_ref", "add_missing"):
            ref_id = f"indep_{seq}"
            phase = r.get("annotation_phase") or ("post_overlay_audit" if r.get("overlay_ever_shown_on_tile") else "pre_overlay_independent")
            entry = {
                "ref_id": ref_id,
                "obb": list(r["final_obb"]) if r.get("final_obb") is not None else None,
                "active": r.get("final_obb") is not None,
                "decision": "reference_obb",
                "annotation_phase": phase,
                "overlay_visible_at_draw": bool(r.get("overlay_visible_at_draw", False)),
                "point_source": r.get("point_source", "independent_unanchored"),
                "initial_seq": seq,
                "latest_seq": seq,
                "revision_count": 0,
                "orig_obj": None,
            }
            t["_by_ref_id"][ref_id] = entry
            t["_seq_to_ref_id"][seq] = ref_id
            continue

        if kind == "object":
            obj_idx = r["obj"]
            sup = r.get("supersedes")
            # Resolve whether this object record revises an earlier add_independent_ref or an earlier object record
            ref_id = None
            if sup is not None and sup in t["_seq_to_ref_id"]:
                ref_id = t["_seq_to_ref_id"][sup]
            elif obj_idx in t["_obj_to_ref_id"]:
                ref_id = t["_obj_to_ref_id"][obj_idx]
            else:
                ref_id = f"obj_{obj_idx}"

            phase = r.get("annotation_phase") or ("post_overlay_audit" if r.get("overlay_ever_shown_on_tile") else "pre_overlay_independent")
            if ref_id in t["_by_ref_id"]:
                entry = t["_by_ref_id"][ref_id]
                entry["obb"] = list(r["final_obb"]) if (dec == "reference_obb" and r.get("final_obb") is not None) else None
                entry["active"] = (dec == "reference_obb" and r.get("final_obb") is not None)
                entry["decision"] = dec
                entry["latest_seq"] = seq
                entry["revision_count"] += 1
                entry["last_revision_phase"] = phase
            else:
                entry = {
                    "ref_id": ref_id,
                    "obb": list(r["final_obb"]) if (dec == "reference_obb" and r.get("final_obb") is not None) else None,
                    "active": (dec == "reference_obb" and r.get("final_obb") is not None),
                    "decision": dec,
                    "annotation_phase": phase,
                    "overlay_visible_at_draw": bool(r.get("overlay_visible_at_draw", False)),
                    "point_source": r.get("point_source", "cowc_dot"),
                    "initial_seq": seq,
                    "latest_seq": seq,
                    "revision_count": 0,
                    "orig_obj": obj_idx,
                }
                t["_by_ref_id"][ref_id] = entry
            t["_seq_to_ref_id"][seq] = ref_id
            t["_obj_to_ref_id"][obj_idx] = ref_id

    out = {}
    for tid, t in tiles.items():
        all_entries = sorted(t["_by_ref_id"].values(), key=lambda e: e["initial_seq"])
        active_refs = [e for e in all_entries if e["active"] and e["obb"] is not None]
        excluded_refs = [e for e in all_entries if not (e["active"] and e["obb"] is not None)]
        pre_cnt = sum(1 for e in active_refs if e["annotation_phase"] == "pre_overlay_independent")
        post_cnt = sum(1 for e in active_refs if e["annotation_phase"] == "post_overlay_audit")
        legacy_objs = {e["orig_obj"]: (e["obb"] if e["active"] else None) for e in all_entries if e["orig_obj"] is not None}
        legacy_added = [e["obb"] for e in active_refs if e["orig_obj"] is None]
        out[tid] = {
            "active_refs": active_refs,
            "excluded_refs": excluded_refs,
            "pre_overlay_count": pre_cnt,
            "post_overlay_count": post_cnt,
            "overlay_ever_shown": t["overlay_ever_shown"],
            "complete": t["complete"],
            "city": t["city"],
            "source_image": t["source_image"],
            "imaging_condition": t["imaging_condition"],
            "partition": t["partition"],
            "tile_name": t["tile_name"],
            "objects": legacy_objs,
            "added": legacy_added,
        }
    return out


def associate_points_to_references(
    orig_objects,
    active_refs,
    gsd_m=0.15,
    gate_m=ASSOCIATION_GATE_M,
    containment_buffer_px=CONTAINMENT_BUFFER_PX,
):
    """Deterministic one-to-one association between original COWC/EAGLE points and independent reference OBBs.

    orig_objects: list of dicts with keys 'obj' (int index) and 'point' ([x, y]), optionally 'point_source'.
    active_refs:  list of dicts from reconstruct_tile_references()[tid]['active_refs'].

    Preserves:
      * matched_pairs (1-to-1)
      * unmatched_refs (reference vehicles missed by original points)
      * unmatched_orig_points, split into:
          - duplicate_orig_points (within gate/containment of an already-matched reference vehicle)
          - non_vehicle_orig_points (outside gate/containment of every reference vehicle)
    """
    gate_px = float(gate_m) / float(gsd_m)
    eligible = [
        o for o in orig_objects
        if o.get("point_source", "cowc_dot") not in ("independent_unanchored", "human_added", "lr_obb_center")
    ]
    refs = list(active_refs)
    n_o, n_r = len(eligible), len(refs)

    if n_o == 0 or n_r == 0:
        return {
            "gate_m": float(gate_m),
            "gate_px": gate_px,
            "containment_buffer_px": float(containment_buffer_px),
            "matched_pairs": [],
            "obj_to_ref": {},
            "unmatched_refs": list(refs),
            "unmatched_orig_points": list(eligible),
            "duplicate_orig_points": [],
            "non_vehicle_orig_points": list(eligible),
        }

    ref_polys = [Polygon(obb_corners(r["obb"])).buffer(containment_buffer_px) for r in refs]
    cost = np.full((n_o, n_r), INFEASIBLE_COST, dtype=np.float64)
    dists = np.zeros((n_o, n_r), dtype=np.float64)
    inside = np.zeros((n_o, n_r), dtype=bool)

    for i, o in enumerate(eligible):
        px, py = float(o["point"][0]), float(o["point"][1])
        pt = Point(px, py)
        for j, r in enumerate(refs):
            cx, cy = float(r["obb"][0]), float(r["obb"][1])
            d = math.hypot(px - cx, py - cy)
            dists[i, j] = d
            inc = bool(ref_polys[j].contains(pt))
            inside[i, j] = inc
            if d <= gate_px or inc:
                # Deterministic tie-breaking via tiny index epsilon
                cost[i, j] = d + 1e-9 * (i * n_r + j)

    ri, ci = linear_sum_assignment(cost)
    matched_pairs = []
    matched_o = set()
    matched_r = set()
    obj_to_ref = {}
    for i, j in zip(ri, ci):
        if cost[i, j] < INFEASIBLE_COST * 0.5:
            matched_o.add(i)
            matched_r.add(j)
            pair = {
                "obj": eligible[i]["obj"],
                "ref_id": refs[j]["ref_id"],
                "ref_obb": refs[j]["obb"],
                "annotation_phase": refs[j].get("annotation_phase"),
                "dist_px": float(dists[i, j]),
                "dist_m": float(dists[i, j] * gsd_m),
                "inside_obb": bool(inside[i, j]),
            }
            matched_pairs.append(pair)
            obj_to_ref[eligible[i]["obj"]] = pair

    unmatched_refs = [refs[j] for j in range(n_r) if j not in matched_r]
    unmatched_orig = [eligible[i] for i in range(n_o) if i not in matched_o]
    dup_orig = []
    non_veh_orig = []
    for i in range(n_o):
        if i in matched_o:
            continue
        # If this extra original point falls within gate or inside ANY matched reference OBB, it is a duplicate point
        is_dup = any((dists[i, j] <= gate_px or inside[i, j]) for j in matched_r)
        if is_dup:
            dup_orig.append(eligible[i])
        else:
            non_veh_orig.append(eligible[i])

    return {
        "gate_m": float(gate_m),
        "gate_px": gate_px,
        "containment_buffer_px": float(containment_buffer_px),
        "matched_pairs": matched_pairs,
        "obj_to_ref": obj_to_ref,
        "unmatched_refs": unmatched_refs,
        "unmatched_orig_points": unmatched_orig,
        "duplicate_orig_points": dup_orig,
        "non_vehicle_orig_points": non_veh_orig,
    }
