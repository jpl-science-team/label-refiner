"""RECLAIM v3.3 timing & productivity telemetry aggregator.

Independently records and aggregates all 11 required timing/throughput metrics:
  1. human_decision_ms         - active time reviewing an annotation & deciding how to proceed
  2. human_editing_ms          - active time modifying annotation geometry
  3. human_active_ms           - human_decision_ms + human_editing_ms (strictly without double-counting)
  4. candidate_compute_ms      - total time spent generating repair candidates (cold_start / warm_cache / uncached)
  5. blocking_wait_ms          - time computation/fetch prevented human annotation progress
  6. background_compute_ms     - background prefetch work overlapping with human activity (never double-counted)
  7. sam_load_ms               - SAM model initialization & cold-start overhead (counted once per session)
  8. system_overhead_ms        - image loading, tile view, saving, and application overhead
  9. idle_break_ms             - unrelated inactivity (>= 30s idle gap or inter-session break), excluded from workflow
 10. total_workflow_ms         - end-to-end productive workflow time = human_active_ms + blocking_wait_ms + system_overhead_ms
 11. review_throughput         - vehicles reviewed per human-active hour and per total workflow hour
     recovery_throughput       - correctly repaired annotations & recovered tiles per human-active/workflow hour

Key invariants:
  * Preserves time spent on superseded revisions (every interaction record's human/wait/overhead time counts).
  * Handles interrupted and resumed sessions (inter-session gaps >= 30s go to idle_break_ms, never total_workflow_ms).
  * Version-aware replay: legacy records (pre-v3.3, e.g. pilot P0) NEVER have unavailable workflow/SAM fields
    fabricated; those fields are explicitly returned as None with an availability note, and mixing legacy pilot
    records with formal v3.3 records is rejected unless explicitly requested.
"""
from datetime import datetime

IDLE_GAP_THRESHOLD_MS = 30_000.0
SCHEMA_V3_3 = "v3.3"


def _parse_ts_ms(ts_str):
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(ts_str).timestamp() * 1000.0
    except Exception:
        return None


def extract_record_timing(rec):
    """Extract normalized timing fields from a single log record (version-aware)."""
    t = rec.get("timing") or {}
    ct = rec.get("compute_timing") or {}
    is_v3_3 = (rec.get("schema_version") == SCHEMA_V3_3) or (t.get("timing_schema") == SCHEMA_V3_3)

    # Human decision / editing / active (always prevent double-counting)
    if "human_decision_ms" in t or "human_editing_ms" in t:
        td = max(0.0, float(t.get("human_decision_ms", 0.0)))
        te = max(0.0, float(t.get("human_editing_ms", 0.0)))
        ta = td + te
    else:
        raw_a = max(0.0, float(t.get("active_ms", 0.0)))
        td = max(0.0, float(t.get("t_decide_ms", raw_a)))
        te = max(0.0, float(t.get("t_edit_ms", max(0.0, raw_a - td))))
        ta = td + te

    if not is_v3_3 and not ct and "blocking_wait_ms" not in t:
        return {
            "schema": "legacy",
            "human_decision_ms": td,
            "human_editing_ms": te,
            "human_active_ms": ta,
            "candidate_compute_ms": None,
            "blocking_wait_ms": None,
            "background_compute_ms": None,
            "sam_load_ms": None,
            "system_overhead_ms": None,
            "idle_break_ms": None,
            "cache_status": None,
        }

    cand_ms = float(ct.get("candidate_compute_ms", t.get("candidate_compute_ms", 0.0)))
    client_block_ms = max(0.0, float(t.get("blocking_wait_ms", 0.0)))
    server_block_ms = max(0.0, float(ct.get("blocking_compute_ms", 0.0)))
    # Never let a zero-valued client blocking_wait_ms override positive measured server blocking_compute_ms;
    # take max() rather than sum() so client wrapper and server compute are never double-counted.
    block_ms = max(client_block_ms, server_block_ms)
    bg_ms = float(ct.get("background_compute_ms", t.get("background_compute_ms", 0.0)))
    sam_ms = float(ct.get("sam_load_ms", t.get("sam_load_ms", 0.0)))
    client_sys_ms = max(0.0, float(t.get("system_overhead_ms", 0.0)))
    server_save_ms = max(0.0, float(ct.get("server_save_ms", 0.0)))
    # When the browser client measures full POST/load round-trips (client_measured_post_overhead=True),
    # do not double-count server_save_ms on top of client_sys_ms.
    sys_ms = client_sys_ms if t.get("client_measured_post_overhead") else max(client_sys_ms, server_save_ms)
    idle_ms = float(t.get("idle_break_ms", 0.0))
    return {
        "schema": SCHEMA_V3_3,
        "human_decision_ms": td,
        "human_editing_ms": te,
        "human_active_ms": ta,
        "candidate_compute_ms": max(0.0, cand_ms),
        "blocking_wait_ms": max(0.0, block_ms),
        "background_compute_ms": max(0.0, bg_ms),
        "sam_load_ms": max(0.0, sam_ms),
        "system_overhead_ms": max(0.0, sys_ms),
        "idle_break_ms": max(0.0, idle_ms),
        "cache_status": ct.get("cache_status"),
    }


def summarize_timing(
    records,
    *,
    n_repaired_annotations=None,
    n_recovered_tiles=None,
    forbid_mixed_schemas=True,
):
    """Aggregate all 11 timing & throughput metrics across a list of log records.

    * Sums interaction time across ALL records (including superseded revisions) so revision effort is preserved.
    * Deduplicates SAM cold-start load per session_id (or once if session_id absent).
    * Detects inter-session resumption gaps (>= IDLE_GAP_THRESHOLD_MS) and routes them into idle_break_ms.
    * Never double-counts background_compute_ms inside human_active_ms or total_workflow_ms.
    """
    interaction_recs = [
        r for r in records
        if r.get("kind") in ("object", "tile", "event")
        and r.get("decision") not in ("policy_update",)
    ]
    if not interaction_recs:
        return {
            "n_records": 0,
            "n_unique_objects": 0,
            "n_revisions": 0,
            "schema_mode": "empty",
            "human_decision_ms": 0.0,
            "human_editing_ms": 0.0,
            "human_active_ms": 0.0,
            "candidate_compute_ms": 0.0,
            "blocking_wait_ms": 0.0,
            "background_compute_ms": 0.0,
            "sam_load_ms": 0.0,
            "system_overhead_ms": 0.0,
            "idle_break_ms": 0.0,
            "total_workflow_ms": 0.0,
            "review_throughput_per_human_active_hr": None,
            "review_throughput_per_workflow_hr": None,
            "recovery_throughput": {
                "repaired_annotations_per_human_active_hr": None,
                "repaired_annotations_per_workflow_hr": None,
                "recovered_tiles_per_human_active_hr": None,
                "recovered_tiles_per_workflow_hr": None,
            },
            "cache_breakdown": {"cold_start": 0, "warm_cache": 0, "uncached": 0, "disabled": 0},
            "session_resumptions": 0,
            "inactivity_rule": f"gaps >= {int(IDLE_GAP_THRESHOLD_MS // 1000)}s classified as idle_break_ms and excluded from productive workflow",
        }

    extracted = [extract_record_timing(r) for r in interaction_recs]
    schemas = {e["schema"] for e in extracted}
    if forbid_mixed_schemas and len(schemas) > 1:
        raise ValueError(
            "Cannot silently combine legacy (pre-v3.3) timing records with formal v3.3 timing records; "
            "evaluate legacy pilot logs separately."
        )
    has_v3_3 = SCHEMA_V3_3 in schemas and len(schemas) == 1

    # Unique objects reviewed (object records + independent ref / add_missing tile records)
    unique_objs = set()
    n_revisions = 0
    for r in interaction_recs:
        if r.get("kind") == "object":
            unique_objs.add((r["tile_id"], r["obj"]))
            if r.get("supersedes") is not None:
                n_revisions += 1
        elif r.get("kind") == "tile" and r.get("decision") in ("add_independent_ref", "add_missing"):
            unique_objs.add((r["tile_id"], f"tile_seq_{r['seq']}"))

    hd = sum(e["human_decision_ms"] for e in extracted)
    he = sum(e["human_editing_ms"] for e in extracted)
    ha = hd + he

    # Inter-session / interruption gap detection
    session_resumptions = 0
    inter_session_idle_ms = 0.0
    prev_ts = None
    prev_sid = None
    for r in interaction_recs:
        if r.get("decision") == "session_resumed":
            session_resumptions += 1
        ts = _parse_ts_ms(r.get("ts"))
        sid = r.get("session_id")
        if prev_ts is not None and ts is not None:
            gap = ts - prev_ts
            if (sid and prev_sid and sid != prev_sid) or gap >= IDLE_GAP_THRESHOLD_MS:
                if sid and prev_sid and sid != prev_sid:
                    session_resumptions += 1
                if gap > 0:
                    inter_session_idle_ms += gap
        prev_ts = ts
        prev_sid = sid

    if not has_v3_3:
        n_obj = len(unique_objs)
        ha_hr = ha / 3_600_000.0
        return {
            "n_records": len(interaction_recs),
            "n_unique_objects": n_obj,
            "n_revisions": n_revisions,
            "schema_mode": "legacy_pre_v3_3",
            "availability_note": "Legacy pre-v3.3 log: SAM load, blocking wait, background compute, system overhead, idle breaks, and total workflow time were not instrumented and are marked unavailable.",
            "human_decision_ms": hd,
            "human_editing_ms": he,
            "human_active_ms": ha,
            "candidate_compute_ms": None,
            "blocking_wait_ms": None,
            "background_compute_ms": None,
            "sam_load_ms": None,
            "system_overhead_ms": None,
            "idle_break_ms": None,
            "total_workflow_ms": None,
            "human_active_ms_per_vehicle": (ha / n_obj) if n_obj else None,
            "total_workflow_ms_per_vehicle": None,
            "review_throughput_per_human_active_hr": (n_obj / ha_hr) if ha_hr > 0 else None,
            "review_throughput_per_workflow_hr": None,
            "recovery_throughput": {
                "repaired_annotations_per_human_active_hr": (n_repaired_annotations / ha_hr) if (n_repaired_annotations is not None and ha_hr > 0) else None,
                "repaired_annotations_per_workflow_hr": None,
                "recovered_tiles_per_human_active_hr": (n_recovered_tiles / ha_hr) if (n_recovered_tiles is not None and ha_hr > 0) else None,
                "recovered_tiles_per_workflow_hr": None,
            },
            "cache_breakdown": None,
            "session_resumptions": session_resumptions,
            "inactivity_rule": f"gaps >= {int(IDLE_GAP_THRESHOLD_MS // 1000)}s excluded from active_ms",
        }

    cand_ms = sum(e["candidate_compute_ms"] for e in extracted)
    block_ms = sum(e["blocking_wait_ms"] for e in extracted)
    bg_ms = sum(e["background_compute_ms"] for e in extracted)
    sys_ms = sum(e["system_overhead_ms"] for e in extracted)
    rec_idle_ms = sum(e["idle_break_ms"] for e in extracted)
    idle_ms = max(rec_idle_ms, inter_session_idle_ms) if rec_idle_ms > 0 else inter_session_idle_ms
    if rec_idle_ms > 0 and inter_session_idle_ms > 0:
        # Both explicit in-session idle breaks and inter-session gaps exist; keep both without double counting same gap
        idle_ms = rec_idle_ms + (inter_session_idle_ms if session_resumptions > 0 else 0.0)

    # Deduplicate SAM cold-start load per session_id (take max per session)
    sam_by_session = {}
    for r, e in zip(interaction_recs, extracted):
        sid = r.get("session_id") or "default"
        sam_by_session[sid] = max(sam_by_session.get(sid, 0.0), e["sam_load_ms"])
    sam_ms = sum(sam_by_session.values())

    # Total productive workflow time excludes idle breaks and does NOT double-count background prefetch
    total_wf_ms = ha + block_ms + sys_ms

    cache_bd = {"cold_start": 0, "warm_cache": 0, "uncached": 0, "disabled": 0}
    for e in extracted:
        cs = e["cache_status"]
        if cs in cache_bd:
            cache_bd[cs] += 1

    n_obj = len(unique_objs)
    ha_hr = ha / 3_600_000.0
    wf_hr = total_wf_ms / 3_600_000.0
    return {
        "n_records": len(interaction_recs),
        "n_unique_objects": n_obj,
        "n_revisions": n_revisions,
        "schema_mode": SCHEMA_V3_3,
        "human_decision_ms": hd,
        "human_editing_ms": he,
        "human_active_ms": ha,
        "candidate_compute_ms": cand_ms,
        "blocking_wait_ms": block_ms,
        "background_compute_ms": bg_ms,
        "sam_load_ms": sam_ms,
        "system_overhead_ms": sys_ms,
        "idle_break_ms": idle_ms,
        "total_workflow_ms": total_wf_ms,
        "human_active_ms_per_vehicle": (ha / n_obj) if n_obj else None,
        "total_workflow_ms_per_vehicle": (total_wf_ms / n_obj) if n_obj else None,
        "review_throughput_per_human_active_hr": (n_obj / ha_hr) if ha_hr > 0 else None,
        "review_throughput_per_workflow_hr": (n_obj / wf_hr) if wf_hr > 0 else None,
        "recovery_throughput": {
            "repaired_annotations_per_human_active_hr": (n_repaired_annotations / ha_hr) if (n_repaired_annotations is not None and ha_hr > 0) else None,
            "repaired_annotations_per_workflow_hr": (n_repaired_annotations / wf_hr) if (n_repaired_annotations is not None and wf_hr > 0) else None,
            "recovered_tiles_per_human_active_hr": (n_recovered_tiles / ha_hr) if (n_recovered_tiles is not None and ha_hr > 0) else None,
            "recovered_tiles_per_workflow_hr": (n_recovered_tiles / wf_hr) if (n_recovered_tiles is not None and wf_hr > 0) else None,
        },
        "cache_breakdown": cache_bd,
        "session_resumptions": session_resumptions,
        "inactivity_rule": f"gaps >= {int(IDLE_GAP_THRESHOLD_MS // 1000)}s and inter-session pauses classified as idle_break_ms and excluded from total_workflow_ms",
    }
