#!/usr/bin/env python3
"""Write the RECLAIM v3.1 freeze AMENDMENT (manifests/reclaim_v3_1_freeze.json + .sha256) - partition lock ([t655u]).

reclaim_v3_freeze.json is immutable and is kept byte-exact; this amendment supersedes ONLY its dataset-partition
definitions (city-level -> source-mosaic-level canonical manifest), the renamed within-domain reference bucket and the
code hashes of the files changed by the lock. Methodology, ablations a-f, E0-E5, feedback-efficiency budgets,
decision rules H1-H6, COWC detector-training controls and the physical / computational resolution study are unchanged.
Refuses to overwrite.
"""
import hashlib, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()

CODE = ["partitions.py", "agent/core_v3.py", "agent/core.py", "gui/server.py", "gui/server_v3.py", "gui/static/v3.js", "gui/static/v3.html",
        "gui/static/v3.css", "staging/lr_output.py", "staging/sample_manifest_v3.py", "staging/stage_cowc_v3.py", "staging/audit_partitions_v3_1.py",
        "experiments/v3/eval_human_rounds.py", "experiments/v3/export_detector_lists.py", "agent/policy/neural_ranker_v3.py",
        "agent/verification/acquisition_v3.py", "agent/learning/supervision_v3.py", "evaluation/complete_image.py",
        "manifests/make_canonical_partitions.py", "tests/test_v3_1_partition_lock.py"]

def main():
    out = ROOT / "manifests/reclaim_v3_1_freeze.json"
    if out.exists():
        raise SystemExit("reclaim_v3_1_freeze.json exists and is immutable")
    C = json.loads((ROOT / "manifests/canonical_partitions.json").read_text())
    F = json.loads((ROOT / "manifests/reclaim_v3_freeze.json").read_text())
    parts = {k: {kk: vv for kk, vv in v.items() if kk not in ("counts",)} for k, v in C["partitions"].items()}
    A = {"version": "reclaim_v3_1_freeze_amendment", "written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "authorized_by": ["[t655u]"],
         "written_before": "ANY real-human annotation (audit: zero real human feedback records exist on MosaGaming or the box)",
         "amends": {"file": "manifests/reclaim_v3_freeze.json", "sha256": sha("manifests/reclaim_v3_freeze.json"), "kept_byte_exact": True},
         "superseded_sections": {
             "dataset_partitions": "replaced by the canonical source-mosaic partitions below (v3 defined cowc_dev_feedback by CITY with source_mosaics=null, which is what let a city-level smoke-test manifest put Selwyn LEFT 0004 into cowc_feedback_pool)",
             "campaign.buckets.cowc_reference_heldout_dev_mosaics": "renamed cowc_reference_within_domain (identical 20 tiles); the old name is refused",
             "code_sha256": "superseded by code_sha256 below"},
         "unchanged": ["initial_policy (v3_init artifacts byte-identical)", "repair_procedures", "campaign allocation (same 200 tiles)", "session_protocol",
                       "acquisition", "evaluation_criteria + decision rules H1-H6", "feedback_efficiency", "annotation_ablations a-f",
                       "eagle_weak_supervision_benchmark E0-E5 + point perturbation", "cross_dataset_generalization incl. resolution study",
                       "downstream_evaluation", "detector_training (NOT AUTHORIZED)", "eagle_authorization_request (still PENDING)"],
         "canonical_partition_manifest": {"path": "manifests/canonical_partitions.json", "sha256": sha("manifests/canonical_partitions.json"),
                                          "manifest_version": C["manifest_version"], "enforcement_module": "partitions.py (pinned CANONICAL_SHA256)"},
         "dataset_partitions": parts,
         "bucket_partitions": {b: {k: d[k] for k in ("mode", "allowed_partitions", "record_partition", "policy_training", "formal_analysis", "n_tiles")}
                               for b, d in C["buckets"].items()},
         "detector_training_imagery_rule": "when detector training is authorized: COWC training imagery only from cowc_dev_feedback mosaics; validation only Vaihingen (cowc_detector_dev_val); annotation-evaluation mosaics and sealed sets never enter training (experiments/v3/export_detector_lists.py)",
         "quarantine": {"manifest": "quarantine/QUARANTINE_MANIFEST.json", "sha256": sha("quarantine/QUARANTINE_MANIFEST.json")},
         "partition_audit": {"report": "reports/partition_audit_v3_1.json", "sha256": sha("reports/partition_audit_v3_1.json")},
         "live_ranker": {"class": "NeuralRankerV3", "auxiliary_quality_head": False, "auto_accept": False,
                         "artifacts": F["initial_policy"]["artifacts"]},
         "code_sha256": {p: sha(p) for p in CODE}}
    out.write_text(json.dumps(A, indent=1) + "\n")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(f"{h}  reclaim_v3_1_freeze.json\n")
    print(h)

if __name__ == "__main__":
    main()
