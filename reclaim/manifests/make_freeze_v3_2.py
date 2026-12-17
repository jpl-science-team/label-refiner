#!/usr/bin/env python3
"""Write the RECLAIM v3.2 pre-annotation freeze AMENDMENT (manifests/reclaim_v3_2_freeze.json + .sha256, [t656u]).

Preserves manifests/canonical_partitions.json (v3.1-lock-1), manifests/reclaim_v3_freeze.json, and
manifests/reclaim_v3_1_freeze.json 100% byte-for-byte untouched. Incorporates Bridgit's 10 final pre-annotation
protocol checks before formal human annotation begins.
"""
import hashlib, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


CODE = [
    "partitions.py",
    "agent/core_v3.py",
    "agent/core.py",
    "gui/server.py",
    "gui/server_v3.py",
    "gui/static/v3.js",
    "gui/static/v3.html",
    "gui/static/v3.css",
    "staging/lr_output.py",
    "staging/sample_manifest_v3.py",
    "staging/stage_cowc_v3.py",
    "staging/audit_partitions_v3_1.py",
    "experiments/v3/eval_human_rounds.py",
    "experiments/v3/export_detector_lists.py",
    "agent/policy/neural_ranker_v3.py",
    "agent/verification/acquisition_v3.py",
    "agent/learning/supervision_v3.py",
    "evaluation/complete_image.py",
    "manifests/make_canonical_partitions.py",
    "manifests/make_protocol_arms_v3_2.py",
    "manifests/make_freeze_v3_2.py",
    "tests/test_v3_1_partition_lock.py",
    "tests/test_v3_2_pre_annotation_checks.py",
]


def main():
    out = ROOT / "manifests/reclaim_v3_2_freeze.json"
    C = json.loads((ROOT / "manifests/canonical_partitions.json").read_text())
    F31 = json.loads((ROOT / "manifests/reclaim_v3_1_freeze.json").read_text())
    arms = json.loads((ROOT / "manifests/protocol_arms_v3_2.json").read_text())

    # Verify canonical_partitions.json and partitions.py are byte-identical to v3.1
    assert sha("manifests/canonical_partitions.json") == F31["canonical_partition_manifest"]["sha256"]
    assert sha("partitions.py") == F31["code_sha256"]["partitions.py"]

    A = {
        "version": "reclaim_v3_2_freeze_amendment",
        "written": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "authorized_by": ["[t656u]"],
        "written_before": "ANY formal real-human annotation (8-tile usability pilot authorized by [t656u]; formal campaign starts after v3.2 checks pass)",
        "amends": {
            "v3_freeze": {"file": "manifests/reclaim_v3_freeze.json", "sha256": sha("manifests/reclaim_v3_freeze.json"), "kept_byte_exact": True},
            "v3_1_freeze": {"file": "manifests/reclaim_v3_1_freeze.json", "sha256": sha("manifests/reclaim_v3_1_freeze.json"), "kept_byte_exact": True},
        },
        "canonical_partition_manifest": {
            "path": "manifests/canonical_partitions.json",
            "sha256": sha("manifests/canonical_partitions.json"),
            "manifest_version": C["manifest_version"],
            "unchanged_from_v3_1": True,
            "enforcement_module": "partitions.py",
            "partitions_py_sha256": sha("partitions.py"),
        },
        "check_1_detector_comparison_matrix": {
            "paired_seeds": [0, 1, 2],
            "n_seeds": 3,
            "cowc_conditions": {
                "C0": "Original unmodified VS Label Refiner annotations (raw_vs_lr only: lr_matched + lr_unmatched_obb; no placeholders, no RECLAIM repairs, no recovered imagery) on cowc_dev_feedback mosaics",
                "C1": "Best fixed/static repair annotations on the identical C0 image set (no feedback updates, no recovered imagery)",
                "C2": "RECLAIM without feedback updates (frozen v3_init policy) on the identical C0 image set (no recovered imagery)",
                "C3": "RECLAIM with real human full-vector feedback (NeuralRankerV3 trained on cowc_feedback_pool dev feedback only) on the identical C0 image set (pure annotation-quality control, zero image-count confound)",
                "C4": "RECLAIM with real human full-vector feedback PLUS recovered imagery (tiles previously dropped/flagged as needs_refinement equivalent, strictly within cowc_dev_feedback mosaics; separate image-recovery control vs C3)",
            },
            "eagle_conditions": {
                "E0": "Original expert EAGLE OBBs (reference, not a guaranteed upper bound)",
                "E1": "Original Label Refiner annotations from point-only supervision",
                "E2": "Best fixed/static repair annotations on the identical E0 image set",
                "E3": "RECLAIM without feedback updates (v3_init / stateless prior) on the identical E0 image set",
                "E4": "RECLAIM with partial binary feedback (SIMULATED from expert geometry, matched budget) on the identical E0 image set",
                "E5": "RECLAIM with full-vector feedback (SIMULATED from expert geometry) on the identical E0 image set",
            },
            "n_cowc_conditions": 5,
            "n_eagle_conditions": 6,
            "total_conditions": 11,
            "total_primary_runs": 33,
            "image_recovery_controls": {
                "cowc_pure_label_quality": "C3 vs C0/C1/C2 on identical training image identities",
                "cowc_image_recovery_contribution": "C4 vs C3 isolates the downstream gain of recovered imagery separately from label-quality repair",
            },
            "shared_controls": [
                "COWC training strictly restricted to cowc_dev_feedback mosaics (Toronto 03553, 03559; Selwyn RIGHT 0001, 0003); dev validation strictly Vaihingen; sealed final eval strictly Potsdam + Columbus (single pre-registered evaluation)",
                "Identical detector architecture, hyperparameters, pretrained weights, paired seeds {0, 1, 2}, optimization budget, augmentation, and input resolution across all conditions",
                "EAGLE E0-E5 share identical image identities, class mapping (small vehicle), and object inclusion (matched by point id)",
            ],
            "detector_training_status": "NOT AUTHORIZED — do not launch detector training until formal human annotation and H1-H6 validation complete (and EAGLE dev_calibration/dev_validation receive explicit approval)",
        },
        "check_2_primary_detector_localization_metrics": {
            "primary_metrics": ["AP50", "AP75", "AP50:95"],
            "iou_definition": "exact Shapely polygon rotated IoU (evaluation/metrics.py:poly_iou); NO ProbIoU anywhere",
            "ap_definition": "VOC all-point interpolation, all GT in denominator, greedy confidence-descending matching; EAGLE ignore regions (>=50% overlap) excluded",
            "implementation": "evaluation/complete_image.py:detector_polygon_ap_suite",
        },
        "check_3_evaluation_endpoints": {
            "complete_tile_recovery": {
                "formula": "I(tp == n_ref and fp == 0 and fn_missing == 0 and duplicates == 0) per tile at IoU >= tau (primary tau=0.50; strict tau=0.70 also reported), averaged over tiles",
                "code_field": "complete_tile_recovery / complete_tile_recovery_rate (strict: complete_tile_recovery_strict_rate)",
            },
            "annotation_coverage": {
                "formula": "tp / n_ref (fraction of reference vehicles matched 1-to-1 at IoU >= tau; 1.0 when n_ref == 0)",
                "code_field": "annotation_coverage",
            },
            "incorrect_acceptance": {
                "formula_decision_level": "|{r in {approve_candidate, keep_original} : ref is None or poly_iou(final_obb, ref_obb) < tau}| / |{approve_candidate, keep_original}| (primary tau=0.70, secondary tau=0.50)",
                "formula_label_level": "fp / n_pred = 1 - precision",
                "code_field": "incorrect_acceptance_from_decisions() / incorrect_acceptance_label_rate",
            },
            "missing_annotations": {
                "formula": "fn_missing = |unmatched_ref|; missing_rate = fn_missing / n_ref = 1 - annotation_coverage",
                "code_field": "fn_missing / missing_rate",
            },
            "duplicate_annotations": {
                "formula": "duplicates = |{i in unmatched_pred : max_j poly_iou(pred_i, matched_ref_j) >= tau / 2}|; duplicate_rate = duplicates / n_pred",
                "code_field": "duplicates / duplicate_rate",
            },
        },
        "check_4_randomized_timed_protocol_arms": {
            "manifest": "manifests/protocol_arms_v3_2.json",
            "manifest_sha256": sha("manifests/protocol_arms_v3_2.json"),
            "seed": arms["seed"],
            "source_bucket": "cowc_feedback_pool",
            "source_partition": "cowc_dev_feedback",
            "subset_of_95_tile_cowc_feedback_pool": True,
            "excluded_from_standard_feedback_session": True,
            "standard_feedback_remaining_tiles": 77,
            "frozen_policy_pinned": "v3_init (ACTIVE.json ignored; POST /api/v3/policy/update returns HTTP 403 on all 3 arms)",
            "counterbalancing": arms["counterbalancing"],
            "disjoint_verified": True,
            "n_total_tiles": arms["n_total_tiles"],
            "arms": {k: {"n_tiles": v["n_tiles"], "n_vehicles_dots": v["n_vehicles_dots"], "density_bins": v["density_bins"], "mean_serial_position": v["mean_serial_position"]} for k, v in arms["arms"].items()},
            "timing_fields": ["active_ms (idle gaps > 30 s excluded)", "t_decide_ms", "t_edit_ms"],
            "cli_flags": ["--protocol-arm {standard,binary_verification,complete_correction,conventional_inspection}", "--arm-half {1,2}"],
            "independent_quality_and_recovery_measurement": "Human approvals (approve_candidate/keep_original) are NEVER treated as proof of geometric correctness; objective point-level coverage/missing/duplicates use COWC dots (point_level_completeness_metrics), and geometric quality/recovery use independent blinded reference OBBs + downstream detector polygon AP50/AP75/AP50:95.",
        },
        "iaa_repeat_isolation": {
            "log_path_rule": "logs/v3/iaa_repeat/<round>__iaa_repeat.jsonl (pass_id='p1' hard-blocked)",
            "original_reference_immutability": "iaa_repeat can never overwrite or merge into cowc_reference_utah, cowc_reference_within_domain, or eagle_blinded_agreement; load_reference() enforces bucket and pass_id match",
        },
        "check_5_independent_reference_point_free_mode": {
            "initial_view": "point-free (no COWC dots, no LR boxes, no agent proposals rendered on tile open)",
            "optional_audit_overlay": "explicit checkbox 'Show original COWC points (completeness audit)' calls POST /api/v3/overlay_event and logs point_overlay_shown / point_overlay_hidden with active_ms and n_boxes_before_overlay",
            "unanchored_center_rule": "independent reference OBB centers are drawn directly from the image (center_anchored_to_cowc_dot=false; point_source='independent_unanchored') and NEVER snapped to original COWC dots",
            "provenance_tags": ["pre_overlay_independent", "post_overlay_audit"],
        },
        "check_6_statistical_endpoints_and_ci_H1_H6": {
            "cluster_bootstrap": "source-mosaic-level cluster bootstrap (2000 resamples, percentile 95% CI; BCa/exact enumeration reported alongside when cluster count is small)",
            "small_cluster_caveat": "Within-domain held-out evaluation has 2 source mosaics (Toronto 03747, Selwyn LEFT 0004): mosaic-level bootstrap has only 2 clusters, so per-mosaic point estimates + tile-cluster bootstrap CIs within each mosaic are reported alongside the pooled estimate rather than over-claiming mosaic-bootstrap precision on n=2 clusters; Utah has 9 source mosaics (primary mosaic-level cluster bootstrap).",
            "density_stratification": ["sparse(<10)", "medium(10-39)", "dense(>=40)"],
            "hypotheses": {
                "H1": {
                    "endpoint": "mean exact-polygon rotated IoU and frac(IoU >= 0.70) on Utah blinded reference (9 mosaics)",
                    "comparator": "best of {static best fixed procedure, stateless diagnostics, frozen v3_init}",
                    "matched_budget": "full available cowc_feedback_pool dev feedback (12 fixed repair procedures, matched compute)",
                    "decision_rule": "delta mean IoU >= +0.010 AND delta frac(IoU >= 0.70) >= +0.020, with 95% source-mosaic cluster bootstrap CI lower bound > 0",
                },
                "H2": {
                    "endpoint": "mean exact-polygon rotated IoU and frac(IoU >= 0.70) on Utah blinded reference",
                    "comparator": "full-vector supervision vs partial binary supervision",
                    "matched_budget": "largest common matched human-time budget (from {300, 600, 1200, 2400, 4800 s}) averaged over logged order + 5 tile permutations",
                    "decision_rule": "full > partial with 95% source-mosaic cluster bootstrap CI lower bound > 0",
                },
                "H3": {
                    "endpoint": "mean exact-polygon rotated IoU on Utah blinded reference",
                    "comparator": "NeuralRankerV3 vs feature-matched logistic (FeatureMatchedLogistic)",
                    "matched_budget": "evaluated across all 6 finite time/correction budgets + 'all'",
                    "decision_rule": "neural > logistic at >= 4 of 6 finite budgets AND at 'all'",
                },
                "H4": {
                    "endpoint": "marginal Utah mean-IoU gain per human hour (and direct timed arm comparison)",
                    "comparator": "complete geometric corrections vs binary approvals/keeps (both offline replay at matched time AND randomized disjoint protocol arms binary_verification vs complete_correction)",
                    "matched_budget": "matched active human time (active_ms)",
                    "decision_rule": "corrections gain per human hour > approvals/keeps gain per human hour",
                },
                "H5": {
                    "endpoint": "per-mosaic H1 direction/gain across source mosaics",
                    "comparator": "full-feedback NeuralRankerV3 vs best static/stateless/v3_init",
                    "matched_budget": "full cowc_feedback_pool dev feedback",
                    "decision_rule": "H1 positive gain holds on >= 6 of 9 Utah mosaics AND on the within-domain held-out mosaics (Toronto 03747, Selwyn LEFT 0004 reported individually)",
                },
                "H6": {
                    "endpoint": "complete-image F1 at exact-polygon IoU >= 0.50 (plus complete_tile_recovery, annotation_coverage, missing_rate, duplicate_rate)",
                    "comparator": "RECLAIM final label set vs original unmodified VS Label Refiner (B0 / C0)",
                    "matched_budget": "complete-tile evaluation on Utah and within-domain blinded references",
                    "decision_rule": "complete-image F1 >= original VS Label Refiner (B0) without increasing duplicate_rate or missing_rate",
                },
            },
        },
        "check_7_vs_lr_provenance_separation": {
            "taxonomy": {
                "raw_vs_lr": "unmodified VS Label Refiner OBBs (baseline_source in {'lr_matched', 'lr_unmatched_obb'}; 2,778 + 11 = 2,789 allocated COWC objects); exact C0 baseline",
                "reconstructed_placeholder": "reconstructed 32 px axis-aligned dot placeholders where VS LR dropped the dot (baseline_source == 'lr_dropped_placeholder'; 61 allocated COWC objects)",
                "reclaim_bugfixed": "RECLAIM-repaired, human-corrected, or human-added annotations (never overwrite original_obb or raw VS label files on disk)",
            },
            "code_helper": "agent/core_v3.py:classify_baseline_provenance",
        },
        "check_8_ablation_reconstructibility": {
            "offline_reconstructible_from_saved_logs": [
                "a_no_feedback_updates (frozen v3_init)",
                "b_no_full_vector_supervision (partial binary labels derived from saved candidate lists at matched active_ms)",
                "c_no_candidate_diagnostics (NeuralRankerV3 trained on procedure one-hot + descriptors only)",
                "d_no_neural_ranking (FeatureMatchedLogistic on identical saved candidate diagnostics)",
                "e_no_prioritized_query_selection (leak-free replay of random / alpha / recovery_deficit / union_bound / uncertainty vs tile_completion)",
                "f_no_adaptive_repair_selection (single best fixed procedure evaluated on saved candidates)",
                "feedback_efficiency curves at cumulative complete-correction budgets {0, 25, 50, 100, 200, all} + 5 tile permutations",
            ],
            "requires_separate_randomized_sessions": [
                "Human-effort timing comparison between binary_verification and complete_correction (cannot isolate pure binary cognitive/interaction time from a full-correction session; run via --protocol-arm binary_verification vs --protocol-arm complete_correction on disjoint matched triplets)",
                "Conventional inspection baseline timing and edit behavior without RECLAIM candidates/ranking (run via --protocol-arm conventional_inspection on its disjoint 6-tile triplet arm)",
                "Any live interactive acquisition-order study testing human fatigue or within-session learning-order effects (if ever requested beyond leak-free offline replay)",
            ],
        },
        "check_9_candidate_and_cache_isolation": {
            "guarantees": [
                "Blinded reference sessions never create or write candidate cache files, never run prefetch, block /api/v3/candidates (HTTP 403 / BlindedViolation), and return None from f_estimate()",
                "Candidate generation (_object_features) and diagnostic extraction consume ONLY image pixels, original point, and original/neighbor OBBs — never tile['reference'] or reference_obb",
                "Caches are strictly segregated per bucket (gui/session/v3_cache/<bucket>/) and policy updates accept only trainable cowc_feedback_pool dev_feedback records on cowc_dev_feedback source mosaics",
            ],
        },
        "check_10_resolution_sweep_and_gsd_protocol": {
            "computational_input_resolution_sweep_px": [256, 384, 480, 512, 544, 640, 768, 1024],
            "n_computational_sizes": 8,
            "simulated_physical_gsd_degradation": {
                "target_gsd_cm": [15, 30, 60],
                "cowc_native_gsd_cm": 15.0,
                "eagle_native_gsd_source": "per-image manifest gsd_cm_best_estimate",
                "eligibility_rule": "degraded copy at target GSD is generated ONLY when native_gsd_cm <= target_gsd_cm; upsampling is NEVER claimed as higher physical resolution",
                "resampling_operator": "anti-aliased area downsampling (cv2.INTER_AREA) to physical target scale; explicitly reported as synthetic area-downsampled degradation (no fabricated optical PSF/sensor noise unless separately pre-registered)",
                "label_transform_rule": "reference/training OBBs are proportionally transformed to degraded pixel coordinates (never regenerated independently per GSD)",
                "partition_inheritance": "every degraded or resampled derivative inherits the exact canonical source-mosaic / source-image partition of its parent (enforced by partitions.py)",
            },
        },
        "authorization_status": {
            "pilot_usability_8_tiles": "AUTHORIZED ([t656u])",
            "formal_human_annotation": "READY upon v3.2 pre-annotation check confirmation",
            "eagle_muc_region": "EXCLUDED from untouched final-test claims ([t656u])",
            "eagle_dev_calibration_57_and_dev_validation_24": "LOCKED / PENDING Bridgit's explicit confirmation (unfilled placeholder in [t656u]; zero images opened)",
            "sealed_final_test_imagery": "SEALED / UNOPENED (Potsdam, Columbus, all remaining EAGLE final-test geo groups)",
            "detector_training": "NOT AUTHORIZED",
        },
        "code_sha256": {p: sha(p) for p in CODE},
    }

    raw = (json.dumps(A, indent=1) + "\n").encode("utf-8")
    out.write_bytes(raw)
    h = hashlib.sha256(raw).hexdigest()
    out.with_suffix(".sha256").write_text(f"{h}  reclaim_v3_2_freeze.json\n")
    print("Wrote", out, "sha256=", h)


if __name__ == "__main__":
    main()
