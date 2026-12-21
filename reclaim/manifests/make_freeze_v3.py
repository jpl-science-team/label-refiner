#!/usr/bin/env python3
"""Write the immutable RECLAIM v3 freeze & pre-registration manifest (manifests/reclaim_v3_freeze.json + .sha256).
Written BEFORE any real-human annotation exists. Refuses to overwrite an existing freeze."""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.tools.library import ACTIONS
from agent.policy.neural_ranker_v3 import NeuralRankerV3, V3_EXCLUDED_DIAG, V3_EXCLUDED_DESC

W = Path("/workspace/reclaim-v3-work")
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    out = ROOT / "manifests/reclaim_v3_freeze.json"
    if out.exists() and "--force-new" not in sys.argv:
        raise SystemExit("freeze exists: it is immutable")
    alloc = json.loads((W / "alloc_summary.json").read_text()); eag = json.loads((W / "eagle_alloc.json").read_text())
    req = json.loads((W / "eagle_request.json").read_text())
    S = {"blinded_reference_s_per_vehicle": 12, "feedback_s_per_vehicle": 8, "tile_overhead_s": 30}
    def hours(n_veh, n_tiles, spv):
        return round((n_veh * spv + n_tiles * S["tile_overhead_s"]) / 3600, 2)
    ev_n = {"eagle_human_verification": sum(eag["n"][t] for t in eag["eagle_human_verification"]),
            "eagle_blinded_agreement": sum(eag["n"][t] for t in eag["eagle_blinded_agreement"])}
    buckets = {
        "pilot_usability": dict(mode="pilot", tiles=alloc["pilot_usability"]["tiles"], est_vehicles=alloc["pilot_usability"]["dots"],
                                est_hours=hours(alloc["pilot_usability"]["dots"], alloc["pilot_usability"]["tiles"], 8),
                                use="GUI usability + timing calibration only; EXCLUDED from every formal evaluation, learning curve and policy update"),
        "cowc_feedback_pool": dict(mode="dev_feedback", tiles=alloc["cowc_feedback_pool"]["tiles"], est_vehicles=alloc["cowc_feedback_pool"]["dots"],
                                   est_hours=hours(alloc["cowc_feedback_pool"]["dots"], alloc["cowc_feedback_pool"]["tiles"], 8),
                                   use="real human feedback (approve / keep / complete correction / duplicate / missing); the ONLY data allowed to update the policy"),
        "cowc_reference_utah": dict(mode="blinded_reference", tiles=alloc["cowc_reference_utah"]["tiles"], est_vehicles=alloc["cowc_reference_utah"]["dots"],
                                    est_hours=hours(alloc["cowc_reference_utah"]["dots"], alloc["cowc_reference_utah"]["tiles"], 12),
                                    use="PRIMARY independent geometric reference (fresh city, 9 source mosaics x 6 tiles, density-stratified); never trains"),
        "cowc_reference_heldout_dev_mosaics": dict(mode="blinded_reference", tiles=alloc["cowc_reference_heldout_dev_mosaics"]["tiles"],
                                    est_vehicles=alloc["cowc_reference_heldout_dev_mosaics"]["dots"],
                                    est_hours=hours(alloc["cowc_reference_heldout_dev_mosaics"]["dots"], alloc["cowc_reference_heldout_dev_mosaics"]["tiles"], 12),
                                    use="within-city cross-mosaic reference (Toronto + Selwyn mosaics never used for feedback); never trains"),
        "iaa_repeat": dict(mode="blinded_reference (second pass, pass_id=iaa_repeat)", tiles=alloc["iaa_repeat"]["tiles"], est_vehicles=alloc["iaa_repeat"]["dots"],
                           est_hours=hours(alloc["iaa_repeat"]["dots"], alloc["iaa_repeat"]["tiles"], 12),
                           use="intra-annotator consistency: 12 reference tiles re-annotated >= 7 days after the first pass, logged separately, never replaces pass p1; optional second annotator uses the same tiles with --annotator"),
        "eagle_human_verification": dict(mode="eagle_verification", tiles=len(eag["eagle_human_verification"]), est_vehicles=ev_n["eagle_human_verification"],
                                         est_hours=hours(ev_n["eagle_human_verification"], len(eag["eagle_human_verification"]), 8),
                                         tile_ids=eag["eagle_human_verification"],
                                         use="real human timing + agreement of verified geometry vs existing EAGLE expert OBBs (calibrates the simulated cost model 1 vs 4); never trains; no relabelling of new EAGLE images"),
        "eagle_blinded_agreement": dict(mode="blinded_reference", tiles=len(eag["eagle_blinded_agreement"]), est_vehicles=ev_n["eagle_blinded_agreement"],
                                        est_hours=hours(ev_n["eagle_blinded_agreement"], len(eag["eagle_blinded_agreement"]), 12),
                                        tile_ids=eag["eagle_blinded_agreement"],
                                        use="human-vs-expert geometric agreement (reference noise floor) on already expert-annotated tiles; never trains"),
    }
    for b in buckets:
        if b in alloc:
            buckets[b].update(by_city=alloc[b]["by_city"], by_mosaic=alloc[b]["by_mosaic"], density=alloc[b]["density"])
    tot_tiles = sum(v["tiles"] for v in buckets.values()); tot_veh = sum(v["est_vehicles"] for v in buckets.values()); tot_h = round(sum(v["est_hours"] for v in buckets.values()), 2)
    F = {
      "version": "reclaim_v3_freeze", "written": time.strftime("%Y-%m-%d %H:%M:%S %z"),
      "written_before": "ANY real-human annotation; no v3 result exists. Changing anything below requires a new, dated freeze (v3.1) that keeps this file.",
      "authorized_by": ["[t653u]", "[t654u]"],
      "preserved": "All v1/v2 scripts, manifests, caches, results and negative findings (v2 R6 acquisition failure: tile completion beat recovery deficit and union bound) are kept verbatim. Previous Pool B / EAGLE LOSO results are NOT fresh validation.",
      "initial_policy": {
        "neural": {"class": "agent/policy/neural_ranker_v3.NeuralRankerV3", "auxiliary_quality_head": False, "objective": "ListNet(softmax(s), softmax(IoU/0.05)) for full vectors; BCE(sigmoid(s_shown), success) for partial labels",
                   "hparams": dict(NeuralRankerV3.HPARAMS, hidden=list(NeuralRankerV3.HPARAMS["hidden"])), "seed": 0,
                   "removed_aux_reason": "v2: neural_no_aux 0.7998 vs 0.7992 mean IoU, 0.8541 vs 0.8524 frac>=0.7; aux success head ECE 0.092 vs logistic 0.041"},
        "features": {"layout": "v2 [diag, diag - mean_K(diag), one-hot(12), descriptors] minus exclusions", "excluded_diagnostics": list(V3_EXCLUDED_DIAG),
                     "excluded_descriptors": list(V3_EXCLUDED_DESC),
                     "reason": "EAGLE label points are exact OBB centres (centre features leak reference information; v2 exploratory removal: 0.8000) and five descriptors have zero variance in the EAGLE init set (standardisation explodes on COWC). Found while integrating, BEFORE any COWC result."},
        "init_training": "all 462 objects of the 3 authorized EAGLE dev images, SIMULATED complete geometry (EAGLE expert OBBs), v2 candidates",
        "artifacts": {f: sha(ROOT / "agent/policy/v3" / f) for f in ("v3_init_neural.pt", "v3_init_logistic.json", "eagle_init_training_set.npz")},
        "baselines": ["feature-matched logistic (logistic_per_procedure_plus_diag, same candidate information) - in EVERY learning curve", "static_rules (v1 RULES)",
                      "static_best_fixed", "stateless_diagnostics (training-free)", "B0 keep original Label Refiner box", "oracle (reference-only upper line)"],
        "update_rule": "refit from scratch on EAGLE init set + all trainable COWC dev records (latest decision per vehicle), same hparams, seed 0; immutable versions v3_rN",
        "auto_accept": False},
      "repair_procedures": list(ACTIONS),
      "dataset_partitions": {
        "cowc_dev_feedback": {"cities": ["Toronto_ISPRS", "Selwyn_LINZ"], "source_mosaics": None, "use": "feedback pool + pilot (pilot excluded from analysis)"},
        "cowc_eval_heldout_mosaic": {"note": "one Toronto + one Selwyn mosaic drawn by seed and held out from feedback; blinded reference only"},
        "cowc_eval_fresh": {"cities": ["Utah_AGRC"], "use": "blinded independent reference only; never updates the policy (hard-blocked + unit-tested)"},
        "eagle_authorized_dev": {"source_images": ["2008-11-28-Muenchen-Verkehr-mitte-yp3x0909.jpg", "2012-04-26-Muenchen-Tunnel_4K0G0080.JPG", "2012-04-26-Muenchen-Tunnel_4K0G0100.JPG"]},
        "forbidden": {"cowc": ["Potsdam_ISPRS", "Columbus_CSUAV_AFRL", "Vaihingen_ISPRS (val: never for training/feedback)"],
                      "eagle": "every EAGLE image outside the 3 authorized dev images (optional_final_test.csv sealed; dev_calibration / dev_validation need explicit approval, see eagle_authorization_request)"},
        "split_unit": "source mosaic / source image (never vehicles or overlapping tiles); only 512-px lattice tiles (no overlap) are allocated"},
      "cowc_staging": {"manifest": "manifests/cowc_v3_staged_manifest.json", "sha256": sha(ROOT / "manifests/cowc_v3_staged_manifest.json"),
                       "label_refiner_variant": "VS (datasets_refined/COWC_512_VS = labels of datasets_refined/yolo_obb/VS used for detector training)",
                       "point_source": {"cowc_dot": "original COWC dot (verbatim)", "eagle_box_center": "exact EAGLE expert OBB centre (simulations)", "lr_obb_center": "LR box without a dot", "human_added": "missing vehicle added by the annotator"}},
      "campaign": {"principle": "single planned campaign; every manual annotation collected ONCE into an append-only hash-chained JSONL (logs/v3/<bucket>/<round>__<pass>.jsonl) replayed by every evaluation and ablation",
                   "order": ["pilot_usability", "cowc_reference_utah", "cowc_reference_heldout_dev_mosaics", "eagle_blinded_agreement", "cowc_feedback_pool", "eagle_human_verification", "iaa_repeat"],
                   "order_reason": "blinded references first so the annotator has not yet seen agent proposals on COWC imagery; IAA repeat last (>= 7 days after pass 1)",
                   "planning_rates": S, "buckets": buckets, "totals": {"tiles": tot_tiles, "est_vehicles": tot_veh, "est_hours": tot_h},
                   "pilot_recalibration": "after the pilot, ONLY the hour estimates may be updated from measured rates; tile allocation, criteria and analyses stay frozen"},
      "session_protocol": {"modes": {"dev_feedback": "candidates ranked by the active NeuralRankerV3; logistic + stateless logged; decisions approve_candidate / keep_original / manual_correction (complete geometry) / mark_duplicate / not_vehicle / quarantine / add_missing / complete_tile",
                                     "blinded_reference": "raw tile + independent points only; no LR boxes, candidates, rankings, f or policy; decisions reference_obb / mark_duplicate / not_vehicle / uncertain / add_missing / complete_tile"},
                           "timing": "active_ms (idle gaps > 30 s excluded), t_decide_ms (selection -> decision or edit start), t_edit_ms (geometry editing)",
                           "policy_updates": "operational updates between feedback rounds only (R1 -> v3_r1 -> R2 ...); the evaluation harness retrains every condition from the same log"},
      "acquisition": {"operational_default": "tile_completion", "retained_for_comparison": ["recovery_deficit", "union_bound", "uncertainty", "random", "alpha"],
                      "f_estimate": "1 - P_logistic(success | keep_original) from candidate diagnostics of the original box",
                      "cost_leakage_audit": "v1/v2 selection used only predicted f / p_best / C_h; oracle costs were charged after selection. Leakage was prevented only by convention (oracle fields in the same dicts); v3 enforces PUBLIC_FIELDS + reveal-after-selection (CostLeakError)."},
      "evaluation_criteria": {
        "primary_metric": "exact polygon rotated IoU (Shapely) vs blinded human reference; tau = 0.70 (secondary 0.50)",
        "complete_image": "Hungarian matching at IoU >= 0.5: precision, recall, F1, missing (FN), duplicates, matched mean IoU; unmatched LR boxes count as predictions",
        "stratification": "every result per source mosaic, per city, per imaging condition (city | brightness bin dark<85 / normal / bright>170 mean grey | density bin <10 / 10-39 / >=40 dots); pooled CIs only by source-image cluster bootstrap (2000, seed 0)",
        "matched_time_budgets_s": [0, 300, 600, 1200, 2400, 4800, "all"], "order_seeds": [0, 1, 2, 3, 4], "order_unit": "tile",
        "supervision_regimes": {"full": "IoU of all 12 candidates vs final human geometry; cost = active_ms", "partial": "binary outcome of the proposed candidate (+ keep success); cost = t_decide_ms"},
        "decision_rules": {
          "H1_conversion_on_real_COWC": "full-feedback NeuralRankerV3 beats the best of {static_rules, static_best_fixed, stateless_diagnostics, v3_init} on Utah mean IoU by >= 0.010 AND frac>=0.7 by >= 0.020 with the source-image bootstrap CI lower bound > 0",
          "H2_full_vs_partial": "at the largest common time budget full-vector beats partial on Utah mean IoU (CI lower bound > 0) for the neural ranker; reported for logistic too",
          "H3_neural_vs_logistic": "neural beats feature-matched logistic at >= 4 of the 6 finite time budgets AND at 'all'",
          "H4_corrections_vs_approvals": "gain over v3_init per human hour higher for correction-derived than approval-derived full vectors, and at matched time",
          "H5_transfer": "H1 holds on >= 6 of 9 Utah source mosaics individually and on the held-out dev mosaics",
          "H6_complete_image": "complete-image F1 after the feedback-trained policy >= F1 of the Label Refiner output (B0) on Utah",
          "negative_results": "every failed rule is reported as failed; thresholds are not changed after results"}},
      "feedback_efficiency": {"complete_correction_budgets": [0, 25, 50, 100, 200, "all"],
                              "real_cowc": "cumulative complete manual corrections in logged order (+5 tile permutations); a budget not reached by the campaign is reported as NOT REACHED, never extrapolated",
                              "simulated_eagle": "the same budgets with EAGLE expert geometry revealed as SIMULATED corrections on authorized EAGLE images (separate table, labelled SIMULATED)",
                              "downstream": "selected detector learning curves at budgets 0 / 50 / 200 / all once detector training is authorized"},
      "annotation_ablations": {
        "a_no_feedback_updates": "v3_init frozen", "b_no_full_vector_supervision": "partial binary labels only (matched time)",
        "c_no_candidate_diagnostics": "NeuralRankerV3 on procedure one-hot + descriptors only", "d_no_neural_ranking": "feature-matched logistic",
        "e_no_prioritized_query_selection": "random / alpha instead of tile completion in the leak-free acquisition replay (logged costs revealed after selection)",
        "f_no_adaptive_repair_selection": "single best fixed procedure", "budget_matching": "identical candidates (compute fixed: 12 procedures + 1 SAM decode per candidate) and identical human-time budgets"},
      "eagle_weak_supervision_benchmark": {
        "status": "DESIGN ONLY - needs Bridgit's explicit approval of additional EAGLE images (eagle_authorization_request) and detector-training authorization",
        "conditions": {"E0": "original EAGLE expert OBBs (reference condition, NOT assumed to be an upper bound)",
                       "E1": "unchanged Label Refiner output from point-only supervision (points = expert OBB centres, perturbed per sensitivity levels)",
                       "E2": "best fixed / static repair annotations", "E3": "RECLAIM without feedback updates (v3_init)",
                       "E4": "RECLAIM with partial binary feedback (SIMULATED from expert geometry)", "E5": "RECLAIM with full-vector feedback (SIMULATED from expert geometry)"},
        "controls": ["identical training image identities and tiles across E0-E5", "identical class mapping (small vehicle) and object inclusion (same objects, matched by point id; E1-E5 never add/drop objects relative to E0)",
                     "identical detector, hyper-parameters, initialization (same pretrained weights + seed set {0,1,2}), optimisation budget (epochs/iterations), augmentation and input resolution",
                     "evaluation on identical expert-annotated held-out EAGLE images (zero source-image, flight-day, campaign and geo-group overlap with training)",
                     "metrics: exact polygon IoU of training annotations vs E0, and dataset-level AP50 / AP50:95 (rotated, exact polygon IoU matching) on the held-out set", "report gap(E0 - E1) and fraction of gap closed (Ek - E1)/(E0 - E1)"],
        "point_perturbation_sensitivity": {"levels_m": [0.0, 0.3, 0.6, 1.2, 2.2], "eagle_px_at_25cm": [0.0, 1.2, 2.4, 4.8, 8.8],
                                           "model": "isotropic 2-D Gaussian radial offset with the stated median radius (seeded), plus one along-axis-only variant at 0.6 m",
                                           "justification": "COWC dot vs Label Refiner VS box centre on the 2,778 matched allocated COWC vehicles: median 3.96 px (0.59 m), p75 8.2 px (1.23 m), p90 14.5 px (2.18 m) at 15 cm; EAGLE points are exact centres (0 m)",
                                           "empirical_level": "after the Utah blinded reference exists: median |COWC dot - reference centre| added as one extra level (defined now, value measured later)"}},
      "cross_dataset_generalization": {
        "transfers": {"within_cowc": "Toronto+Selwyn feedback -> Utah (fresh city) and -> held-out dev mosaics", "within_eagle": "authorized EAGLE dev -> approved held-out EAGLE geo groups",
                      "cowc_to_eagle": "policy trained on COWC feedback evaluated on EAGLE held-out expert geometry", "eagle_to_cowc": "v3_init (EAGLE-only) evaluated on Utah blinded reference"},
        "overlap_rule": "zero source-image, flight-day, campaign and geographic-group overlap between train and evaluation in every transfer",
        "resolution": {"physical_gsd": "COWC native 15 cm; EAGLE native per image (manifest gsd_cm_best_estimate); degraded copies at 15/30/60 cm only where native GSD <= target (degradation_eligible_15_30_60)",
                       "computational_input": "input resizing studied separately from physical GSD; upsampling never claimed as higher physical resolution",
                       "metrics": "exact polygon IoU + consistent dataset-level AP; report expert-vs-weak downstream gap and proportion closed by RECLAIM"}},
      "downstream_evaluation": "recovered imagery evaluated separately: detectors trained on (i) original LR labels, (ii) RECLAIM-recovered labels, (iii) RECLAIM-recovered + images previously rejected (needs_refinement equivalent), identical everything else; evaluated on sealed sets ONLY at the final, single, pre-registered evaluation",
      "detector_training": {"status": "NOT AUTHORIZED in v3 - no detector training until the real COWC feedback methodology is validated (H1-H6 reported)"},
      "eagle_authorization_request": {"status": "PENDING Bridgit's explicit approval - none of these images has been opened",
                                      "source": "/workspace/eagle-audit/manifests/optional_dev_calibration.csv + optional_dev_validation.csv (optional_final_test.csv stays sealed; only manifest rows were read)",
                                      "proposal": "dev_calibration (57 images) = EAGLE training / policy-development pool for E0-E5; dev_validation (24 images) = held-out expert evaluation for E0-E5 and COWC->EAGLE transfer",
                                      "groups": req["groups"], "n_images": len(req["images"]), "n_small_vehicles": sum(i["n_small"] for i in req["images"]),
                                      "images": req["images"],
                                      "issue": "the 3 already-authorized EAGLE dev images belong to geo group MUC_region, which eagle-audit's optional partition assigns to final_test: MUC_region can no longer serve as an untouched final test and must be excluded from any EAGLE final-test claim (decision needed)"},
      "code_sha256": {f: sha(ROOT / f) for f in ("agent/policy/neural_ranker_v3.py", "agent/core_v3.py", "agent/verification/acquisition_v3.py", "agent/learning/supervision_v3.py",
                                                  "evaluation/complete_image.py", "experiments/v3/eval_human_rounds.py", "staging/stage_cowc_v3.py")},
    }
    b = json.dumps(F, indent=1).encode(); out.write_bytes(b)
    (ROOT / "manifests/reclaim_v3_freeze.sha256").write_text(hashlib.sha256(b).hexdigest() + "  reclaim_v3_freeze.json\n")
    print(json.dumps(F["campaign"]["totals"]), hashlib.sha256(b).hexdigest())

if __name__ == "__main__":
    main()
