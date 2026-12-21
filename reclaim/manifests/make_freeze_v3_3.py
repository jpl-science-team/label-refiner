#!/usr/bin/env python3
"""Generate versioned methodology amendment manifests/reclaim_v3_3_freeze.json (+ .sha256).

Documents the v3.3 implementation & experimental readiness audit corrections WITHOUT modifying:
  * canonical_partitions.json (v3.1-lock-1, sha256 faa1405a...)
  * frozen hypotheses H1-H6, thresholds, experimental conditions, or stop criteria
  * existing pilot P0 or future formal annotation logs.
"""
import hashlib, json, time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import partitions as PART

CODE_FILES = [
    "agent/core_v3.py",
    "gui/server_v3.py",
    "gui/static/v3.js",
    "evaluation/complete_image.py",
    "evaluation/log_integrity.py",
    "evaluation/timing_v3.py",
    "evaluation/reference_v3.py",
    "experiments/v3/eval_human_rounds.py",
    "experiments/v3/export_detector_lists.py",
    "experiments/v3/resolution_study.py",
]


def main():
    canon = PART.load_canonical()
    v32_p = ROOT / "manifests/reclaim_v3_2_freeze.json"
    doc = {
        "version": "reclaim-v3.3-audit-amendment",
        "written": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "authorized_by": "pt665u",
        "amends": {
            "manifest": "manifests/reclaim_v3_2_freeze.json",
            "sha256": PART.sha256_file(v32_p),
            "frozen_hypotheses_unchanged": True,
            "frozen_thresholds_unchanged": True,
            "stop_criteria_unchanged": True,
        },
        "canonical_partition_manifest": {
            "path": "manifests/canonical_partitions.json",
            "version": canon.version,
            "sha256": canon.sha256,
            "unchanged": True,
        },
        "point_free_reference_association_frozen": {
            "method": "deterministic 1-to-1 Hungarian assignment (scipy.optimize.linear_sum_assignment) on Euclidean center distance",
            "physical_center_gate_m": 3.375,
            "cowc_15cm_gate_px": 22.5,
            "eagle_25cm_gate_px": 13.5,
            "containment_buffer_px": 2.0,
            "frozen_before_formal_results": True,
            "preserves": [
                "unmatched_refs (missed original points)",
                "unmatched_orig_points",
                "duplicate_orig_points",
                "non_vehicle_orig_points",
                "pre_overlay_independent vs post_overlay_audit phases",
            ],
            "revision_deduplication": "append-only supersedes chain replaces active geometry in place; zero duplicate counting",
            "candidate_generation_isolation": "strictly from original imagery, original points, and VS Label Refiner outputs only; independent reference geometry never enters candidate generation, diagnostics, ranking, or acquisition",
        },
        "timing_telemetry_v3_3": {
            "schema_version": "v3.3",
            "inactivity_threshold_ms": 30000,
            "per_object_reset_on": ["select", "openTile", "decide", "add_independent_ref", "add_missing", "complete_tile"],
            "metrics_recorded_independently": [
                "human_decision_ms", "human_editing_ms", "human_active_ms",
                "candidate_compute_ms", "blocking_wait_ms", "background_compute_ms",
                "sam_load_ms", "system_overhead_ms", "idle_break_ms",
                "total_workflow_ms", "review_throughput", "recovery_throughput",
            ],
            "cache_status_tags": ["cold_start", "warm_cache", "uncached", "disabled"],
            "legacy_pilot_policy": "version-aware replay; legacy pre-v3.3 pilot logs never rewritten and never silently combined with formal v3.3 timings",
        },
        "cumulative_policy_learning": {
            "shared_loader": "agent.core_v3.collect_cumulative_dev_records",
            "used_by": ["AgentV3.policy_update", "experiments.v3.eval_human_rounds.load_dev"],
            "aggregates": "frozen v3_init + ALL authorized cowc_feedback_pool rounds (latest state per (tile_id, obj), preserving cumulative interaction costs across revisions/rounds)",
            "excludes": ["pilot_usability", "cowc_reference_utah", "cowc_reference_within_domain", "iaa_repeat", "quarantined", "conventional_inspection", "binary_verification"],
            "provenance_distinction": "manual_correction (independent human geometric correction) vs approve_candidate (approved candidate geometry, NOT independent GT) vs keep_original (retained original geometry)",
        },
        "statistical_evaluation": {
            "bootstrap": "paired source-mosaic cluster bootstrap (2,000 resamples, seeded, 95% CI on RECLAIM - comparator over identical reference objects & mosaics)",
            "unreached_budgets": "explicitly marked status='unreached' (never extrapolated)",
            "within_domain_caveat": "n=2 source mosaics (Toronto 03747, Selwyn LEFT 0004) reported individually alongside pooled estimate",
        },
        "timed_protocol_arms_independent_ref_finding": {
            "arm_tiles_count": 18,
            "independent_ref_obbs_exist_on_disk": False,
            "cowc_dots_role": "point-level completeness auditing only; never geometric OBB ground truth",
            "proposed_protocol_pending_approval": "Prefer a separate blinded annotator on the 18 arm tiles; if unavailable, run a blinded repeat-reference pass with >=7-day washout interval and explicit memory-bias disclosure while preserving the 18-tile allocation.",
        },
        "code_sha256": {rel: PART.sha256_file(ROOT / rel) for rel in CODE_FILES},
    }
    out = ROOT / "manifests/reclaim_v3_3_freeze.json"
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    h = PART.sha256_file(out)
    (ROOT / "manifests/reclaim_v3_3_freeze.sha256").write_text(f"{h}  reclaim_v3_3_freeze.json\n", encoding="utf-8")
    print(f"Wrote {out} sha256={h}")


if __name__ == "__main__":
    main()
