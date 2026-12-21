"""RECLAIM v3.3 mandatory end-to-end synthetic campaign & readiness audit regression tests.

Covers all requirements of the v3.3 audit without using sealed or unauthorized imagery:
  1. Point-free independent reference reconstruction (revisions, deletions, pre/post-overlay audit, zero dupes)
     + deterministic 1-to-1 COWC point association (missing point, duplicate point, non-vehicle point)
     + leak-free candidate generation for all eligible input objects.
  2. Timing & throughput telemetry (consecutive point-free reset, SAM cold-start/warm-cache/uncached,
     blocking wait vs background compute, repeated edits/revisions, save overhead, idle pauses,
     session interruption/resumption, version-aware legacy replay).
  3. Cumulative multi-round policy learning (operational policy_update() == offline load_dev() across R1 + R2).
  4. Timed 3-arm protocol analysis + frozen-policy update block (403/PolicyLeakError).
  5. All 6 ablations (A-F), unreached budget marking (no extrapolation), paired source-mosaic cluster bootstrap
     (2,000 resamples) & H1-H6 hypothesis evaluation + n=2 small-cluster caveat.
  6. 33-run partition-safe detector export manifest + resolution study (anti-aliased GSD degradation, upsampling forbidden).
  7. Fail-closed log integrity validation (hash chain, canonical hash, dangling supersedes, iaa_repeat pass_id, malformed JSON).
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest


def _ensure_synthetic_images(monkeypatch, tmp_path):
    """On the Linux box (where A:\\ COWC PNGs are not mounted), synthesize deterministic 512x512 RGB images
    so the full pipeline (image load, descriptors, gradients, candidates, eval) executes end-to-end."""
    synth_dir = tmp_path / "synth_imgs"
    synth_dir.mkdir(parents=True, exist_ok=True)
    orig_img = AgentV3.img

    def _patched_img(self, tid):
        if tid not in self._imgs:
            p = Path(self.tiles[tid]["img"])
            if not p.exists():
                sp = synth_dir / f"{tid}.png"
                if not sp.exists():
                    rng = np.random.default_rng(abs(hash(tid)) % (2**32))
                    im = rng.integers(60, 190, size=(512, 512, 3), dtype=np.uint8)
                    cv2.imwrite(str(sp), im)
                self.tiles[tid]["img"] = str(sp)
        return orig_img(self, tid)

    monkeypatch.setattr(AgentV3, "img", _patched_img)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.core_v3 import (
    AgentV3, FeedbackLog, PolicyLeakError, collect_cumulative_dev_records,
)
from evaluation.log_integrity import LogIntegrityError, validate_log_file, validate_log_records
from evaluation.reference_v3 import (
    reconstruct_tile_references, associate_points_to_references, ASSOCIATION_GATE_M,
)
from evaluation.timing_v3 import summarize_timing
from evaluation.complete_image import filter_raw_vs_lr_objects, detailed_geometry_summary
from experiments.v3 import eval_human_rounds as E
from experiments.v3 import export_detector_lists as EXP
from experiments.v3 import resolution_study as RES
import partitions as PART


def test_1_point_free_reference_reconstruction_association_and_zero_leakage(tmp_path, monkeypatch):
    _ensure_synthetic_images(monkeypatch, tmp_path)
    """Multiple point-free refs, revised ref (no double count), deleted ref, pre/post overlay,
    missing original point, duplicate original point, non-vehicle point, and leak-free eval candidates."""
    ag = AgentV3("cowc_reference_utah", "R1", workdir=tmp_path, use_sam=False)
    tids = sorted(ag.tiles)[:2]
    t0, t1 = tids[0], tids[1]

    # Pick 2 real original COWC points on tile 0 so association is grounded in real canonical tile coordinates
    orig_objs_0 = [o for o in ag.tiles[t0]["objects"] if o["point_source"] == "cowc_dot"]
    assert len(orig_objs_0) >= 2
    p0 = orig_objs_0[0]["point"]
    p1 = orig_objs_0[1]["point"]

    # 1) Pre-overlay independent boxes: box A near p0, box B near p1, box C at a vehicle with NO COWC dot (missing original point)
    rA = ag.add_independent_ref(t0, [p0[0] + 1.0, p0[1] - 1.0, 28.0, 14.0, 0.2], timing={"human_decision_ms": 1200, "human_editing_ms": 2300})
    rB = ag.add_independent_ref(t0, [p1[0] - 0.5, p1[1] + 0.5, 30.0, 15.0, 0.4], timing={"human_decision_ms": 1000, "human_editing_ms": 2000})
    rC = ag.add_independent_ref(t0, [480.0, 480.0, 29.0, 13.5, 1.1], timing={"human_decision_ms": 1100, "human_editing_ms": 2100})
    # Extra independent box that will be deleted/marked not_vehicle via revision
    rDel = ag.add_independent_ref(t0, [20.0, 20.0, 25.0, 12.0, 0.0], timing={"human_decision_ms": 500, "human_editing_ms": 1000})

    # 2) Revise box A (must NOT double-count!) and mark rDel as not_vehicle (must be excluded!)
    ag.decide(t0, rA["obj"], "reference_obb", obb=[p0[0], p0[1], 30.0, 14.5, 0.25], timing={"human_decision_ms": 600, "human_editing_ms": 900})
    ag.decide(t0, rDel["obj"], "not_vehicle", timing={"human_decision_ms": 400, "human_editing_ms": 0})

    # 3) Toggle COWC point overlay ON and add 1 post-overlay audit box
    ag.log_overlay_event(t0, True, timing={"human_decision_ms": 200, "human_editing_ms": 0})
    if len(orig_objs_0) >= 3:
        p2 = orig_objs_0[2]["point"]
        ag.add_independent_ref(t0, [p2[0], p2[1], 29.0, 14.0, 0.5], timing={"human_decision_ms": 800, "human_editing_ms": 1500})
    ag.complete_tile(t0, timing={"human_decision_ms": 100, "human_editing_ms": 0}, allow_point_free=True)

    # Complete tile 1 with 1 pre-overlay independent ref
    orig_objs_1 = [o for o in ag.tiles[t1]["objects"] if o["point_source"] == "cowc_dot"]
    q0 = orig_objs_1[0]["point"]
    ag.add_independent_ref(t1, [q0[0], q0[1], 30.0, 14.0, 0.1], timing={"human_decision_ms": 1000, "human_editing_ms": 1800})
    ag.complete_tile(t1, timing={"human_decision_ms": 100, "human_editing_ms": 0}, allow_point_free=True)

    # Reconstruct via fail-closed load_reference
    refs = E.load_reference(tmp_path / "logs/v3", "cowc_reference_utah", pass_id="p1")
    assert refs[t0]["complete"] is True and refs[t1]["complete"] is True
    # Tile 0 should have 3 pre-overlay active refs (rA revised once, rB, rC; rDel excluded) + 1 post-overlay (if >=3 orig objs)
    expected_active = 4 if len(orig_objs_0) >= 3 else 3
    assert len(refs[t0]["active_refs"]) == expected_active
    assert len(refs[t0]["excluded_refs"]) == 1
    assert refs[t0]["pre_overlay_count"] == 3
    if len(orig_objs_0) >= 3:
        assert refs[t0]["post_overlay_count"] == 1

    # Deterministic 1-to-1 association test with synthetic duplicate point + non-vehicle point + missing original point
    synth_orig = [
        {"obj": 0, "point": p0, "point_source": "cowc_dot"},
        {"obj": 1, "point": [p0[0] + 2.0, p0[1] + 2.0], "point_source": "cowc_dot"},   # duplicate of p0
        {"obj": 2, "point": p1, "point_source": "cowc_dot"},
        {"obj": 3, "point": [10.0, 490.0], "point_source": "cowc_dot"},               # non-vehicle point
    ]
    assoc = associate_points_to_references(synth_orig, refs[t0]["active_refs"][:3], gsd_m=0.15)
    assert len(assoc["matched_pairs"]) == 2
    assert len(assoc["unmatched_refs"]) == 1             # box C (480,480) has no original COWC point
    assert len(assoc["duplicate_orig_points"]) == 1      # obj 1 is duplicate of p0
    assert len(assoc["non_vehicle_orig_points"]) == 1    # obj 3 is non-vehicle

    # End-to-end build_eval_candidates() generates candidates for ALL eligible input objects (including unmatched)
    out_pkl = tmp_path / "eval_cands.pkl"
    payload = E.build_eval_candidates("cowc_reference_utah", tmp_path / "logs/v3", out_pkl, use_sam=False)
    evc = payload["evc"]
    assert len(evc) == len(payload["orig_objects_by_tile"][t0]) + len(payload["orig_objects_by_tile"][t1])
    # Attach ground-truth q strictly AFTER candidate generation
    E.attach_q(evc, refs, payload["orig_objects_by_tile"], payload["tile_descriptors"])
    matched_cnt = sum(1 for c in evc.values() if c["matched_to_ref"])
    unmatched_cnt = sum(1 for c in evc.values() if not c["matched_to_ref"])
    assert matched_cnt >= 3
    # Verify both matched-object geometry and complete-image metrics are computed cleanly
    choice = E.select_all(evc, "B0_keep_original")
    ev = E.evaluate(evc, refs, choice, is_raw_vs_lr=True)
    assert ev["pooled"]["median_iou"] is not None
    assert ev["pooled"]["orientation_err_deg"] is not None
    assert ev["complete_image_pooled"]["n_ref"] == len(refs[t0]["active_refs"]) + len(refs[t1]["active_refs"])


def test_2_timing_telemetry_all_11_metrics_revisions_breaks_resumption_and_legacy():
    """Verify v3.3 timing: consecutive resets, SAM cold/warm/uncached, blocking vs background compute,
    revision time preserved, save overhead, idle pauses, session resumption, and version-aware legacy replay."""
    # Verify v3.js uses non-overlapping interval state machine (postWithTiming + _enterBlockingWait + _enterOverhead)
    js_text = (ROOT / "gui/static/v3.js").read_text(encoding="utf-8")
    assert js_text.count("postWithTiming(") >= 5
    assert "_enterBlockingWait()" in js_text and "_leaveBlockingWait()" in js_text
    assert "_enterOverhead()" in js_text and "_leaveOverhead()" in js_text

    recs = [
        {
            "schema_version": "v3.3", "session_id": "s1", "kind": "object", "decision": "approve_candidate",
            "tile_id": "T1", "obj": 0, "ts": "2026-12-17T21:00:00-05:00",
            "timing": {"timing_schema": "v3.3", "human_decision_ms": 2000, "human_editing_ms": 0, "human_active_ms": 2000,
                       "blocking_wait_ms": 1500, "system_overhead_ms": 300, "idle_break_ms": 0},
            "compute_timing": {"candidate_compute_ms": 1500, "blocking_compute_ms": 1500, "background_compute_ms": 800,
                               "sam_load_ms": 3200, "cache_status": "cold_start"},
        },
        # Revision of (T1, 0): supersedes earlier decision; revision human time MUST be preserved!
        {
            "schema_version": "v3.3", "session_id": "s1", "kind": "object", "decision": "manual_correction",
            "tile_id": "T1", "obj": 0, "supersedes": 0, "ts": "2026-12-17T21:00:10-05:00",
            "timing": {"timing_schema": "v3.3", "human_decision_ms": 1000, "human_editing_ms": 4000, "human_active_ms": 5000,
                       "blocking_wait_ms": 50, "system_overhead_ms": 200, "idle_break_ms": 45000},
            "compute_timing": {"candidate_compute_ms": 20, "blocking_compute_ms": 20, "background_compute_ms": 900,
                               "sam_load_ms": 3200, "cache_status": "warm_cache"},
        },
        # Interrupted & resumed session s2 after a 10-minute break -> inter-session gap goes to idle_break_ms!
        {
            "schema_version": "v3.3", "session_id": "s2", "kind": "object", "decision": "keep_original",
            "tile_id": "T1", "obj": 1, "ts": "2026-12-17T21:10:10-05:00",
            "timing": {"timing_schema": "v3.3", "human_decision_ms": 3000, "human_editing_ms": 0, "human_active_ms": 3000,
                       "blocking_wait_ms": 400, "system_overhead_ms": 250, "idle_break_ms": 0},
            "compute_timing": {"candidate_compute_ms": 400, "blocking_compute_ms": 400, "background_compute_ms": 0,
                               "sam_load_ms": 2800, "cache_status": "uncached"},
        },
    ]
    tsum = summarize_timing(recs, n_repaired_annotations=1, n_recovered_tiles=1)
    assert tsum["n_unique_objects"] == 2
    assert tsum["n_revisions"] == 1
    assert tsum["human_decision_ms"] == 6000.0
    assert tsum["human_editing_ms"] == 4000.0
    assert tsum["human_active_ms"] == 10000.0            # revision time preserved, no double-count!
    assert tsum["blocking_wait_ms"] == 1950.0
    assert tsum["background_compute_ms"] == 1700.0       # tracked separately, NOT added to total_workflow_ms!
    assert tsum["system_overhead_ms"] == 750.0
    assert tsum["total_workflow_ms"] == 10000.0 + 1950.0 + 750.0
    assert tsum["sam_load_ms"] == 3200.0 + 2800.0        # deduplicated per session_id (s1 once, s2 once)
    assert tsum["idle_break_ms"] >= 600_000.0            # 10-min break + 45s pause excluded from workflow!
    assert tsum["session_resumptions"] >= 1
    assert tsum["cache_breakdown"] == {"cold_start": 1, "warm_cache": 1, "uncached": 1, "disabled": 0}
    assert tsum["review_throughput_per_human_active_hr"] > tsum["review_throughput_per_workflow_hr"]
    assert tsum["recovery_throughput"]["repaired_annotations_per_workflow_hr"] > 0

    # Version-aware legacy replay (e.g., pilot P0): unavailable fields explicitly None; silent mixing forbidden
    legacy = [{"kind": "object", "decision": "approve_candidate", "tile_id": "T1", "obj": 0,
               "ts": "2026-12-17T20:50:00-05:00", "timing": {"active_ms": 5000, "t_decide_ms": 5000, "t_edit_ms": 0}}]
    lsum = summarize_timing(legacy)
    assert lsum["schema_mode"] == "legacy_pre_v3_3"
    assert lsum["human_active_ms"] == 5000.0
    assert lsum["total_workflow_ms"] is None and lsum["sam_load_ms"] is None
    with pytest.raises(ValueError, match="Cannot silently combine legacy"):
        summarize_timing(legacy + recs, forbid_mixed_schemas=True)


def test_3_cumulative_multi_round_learning_and_e2e_eval_ablations_bootstrap_and_arms(tmp_path, monkeypatch):
    _ensure_synthetic_images(monkeypatch, tmp_path)
    """Full synthetic campaign across R1 + R2 feedback rounds, timed protocol arms (with blocked update),
    cumulative policy_update() == offline load_dev(), all 6 ablations, unreached budgets, and paired bootstrap H1-H6."""
    # Round 1 feedback
    ag1 = AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path, use_sam=False)
    t_r1 = sorted(ag1.tiles)[0]
    ag1.decide(t_r1, 0, "approve_candidate", timing={"human_decision_ms": 2000, "human_editing_ms": 0})
    ag1.decide(t_r1, 1, "manual_correction", obb=ag1.tiles[t_r1]["objects"][1]["original_obb"],
               timing={"human_decision_ms": 1500, "human_editing_ms": 4500})
    m1 = ag1.policy_update("after R1")
    assert m1["n_cowc_records"] == 2
    assert m1["supervision_counts"]["manual_correction"] == 1
    assert m1["supervision_counts"]["approve_candidate"] == 1

    # Round 2 feedback in a NEW log file (R2__p1.jsonl): revise (t_r1, 0) + add new object on t_r2
    ag2 = AgentV3("cowc_feedback_pool", "R2", workdir=tmp_path, use_sam=False)
    t_r2 = sorted(ag2.tiles)[1]
    ag2.decide(t_r1, 0, "manual_correction", obb=ag2.tiles[t_r1]["objects"][0]["original_obb"],
               timing={"human_decision_ms": 1200, "human_editing_ms": 3800})
    ag2.decide(t_r2, 0, "keep_original", timing={"human_decision_ms": 1800, "human_editing_ms": 0})

    # Timed protocol arms on disjoint arm tiles — frozen v3_init, policy update MUST fail!
    arm_conv = AgentV3("cowc_feedback_pool", "ARM_CONV", workdir=tmp_path, use_sam=False, protocol_arm="conventional_inspection", arm_half=1)
    tc = sorted(arm_conv.tiles)[0]
    arm_conv.decide(tc, 0, "keep_original", timing={"human_decision_ms": 2500, "human_editing_ms": 0})
    with pytest.raises(PolicyLeakError):
        arm_conv.policy_update("must fail")

    arm_bin = AgentV3("cowc_feedback_pool", "ARM_BIN", workdir=tmp_path, use_sam=False, protocol_arm="binary_verification", arm_half=1)
    tb = sorted(arm_bin.tiles)[0]
    arm_bin.decide(tb, 0, "approve_candidate", timing={"human_decision_ms": 1900, "human_editing_ms": 0})
    with pytest.raises(PolicyLeakError):
        arm_bin.policy_update("must fail")

    arm_corr = AgentV3("cowc_feedback_pool", "ARM_CORR", workdir=tmp_path, use_sam=False, protocol_arm="complete_correction", arm_half=1)
    tr = sorted(arm_corr.tiles)[0]
    arm_corr.decide(tr, 0, "manual_correction", obb=arm_corr.tiles[tr]["objects"][0]["original_obb"],
                    timing={"human_decision_ms": 1400, "human_editing_ms": 4100})
    with pytest.raises(PolicyLeakError):
        arm_corr.policy_update("must fail")

    # Operational policy_update() on R2 MUST aggregate R1 + R2 + arm_corr (complete_correction is trainable full-vector),
    # while EXCLUDING arm_conv & arm_bin, and matching offline load_dev() identically!
    m2 = ag2.policy_update("after R2 cumulative")
    dev_offline = E.load_dev(tmp_path / "logs/v3")
    assert m2["n_cowc_records"] == len(dev_offline) == 4    # (t_r1,0 revised), (t_r1,1), (t_r2,0), (tr,0)
    assert all(r["protocol_arm"] not in ("conventional_inspection", "binary_verification") for r in dev_offline)
    # Cumulative interaction cost preserved across R1 + R2 revision of (t_r1, 0)
    r_rev = [r for r in dev_offline if r["tile_id"] == t_r1 and r["obj"] == 0][0]
    assert r_rev["decision"] == "manual_correction"
    assert r_rev["cumulative_obj_active_ms"] == 2000.0 + 5000.0

    # Protocol-arm analysis: keeps arms separate & flags unavailable independent OBB refs
    arm_logs = E.load_protocol_arm_logs(tmp_path / "logs/v3")
    arm_res = E.analyze_protocol_arms(arm_logs)
    for arm_name in ("conventional_inspection", "binary_verification", "complete_correction"):
        assert arm_res["arms"][arm_name]["status"] == "analyzed"
        assert arm_res["arms"][arm_name]["independent_obb_verification"]["status"] == "independent_ref_obbs_unavailable"

    # Build 2-mosaic blinded reference set & run full E.run() -> all 6 ablations, unreached budgets, paired H1-H6
    ag_ref = AgentV3("cowc_reference_within_domain", "R1", workdir=tmp_path, use_sam=False)
    by_mosaic = {}
    for tid, t in ag_ref.tiles.items():
        by_mosaic.setdefault(t["source_image"], tid)
    assert len(by_mosaic) == 2
    for tid in by_mosaic.values():
        o0 = [o for o in ag_ref.tiles[tid]["objects"] if o["point_source"] == "cowc_dot"][0]
        ag_ref.add_independent_ref(tid, [o0["point"][0], o0["point"][1], 30.0, 14.0, 0.2], timing={"human_decision_ms": 1000, "human_editing_ms": 2000})
        ag_ref.complete_tile(tid, timing={"human_decision_ms": 100, "human_editing_ms": 0}, allow_point_free=True)

    refs = E.load_reference(tmp_path / "logs/v3", "cowc_reference_within_domain", pass_id="p1")
    refs = {t: m for t, m in refs.items() if m["complete"]}
    payload = E.build_eval_candidates("cowc_reference_within_domain", tmp_path / "logs/v3", tmp_path / "ev_wd.pkl", use_sam=False)
    evc = payload["evc"]
    E.attach_q(evc, refs, payload["orig_objects_by_tile"], payload["tile_descriptors"])
    out = E.run(dev_offline, evc, refs, quick=False, arm_logs=arm_logs)

    # All 6 ablations present
    for k in ("full_reclaim", "a_no_feedback_updates", "b_no_full_vector_supervision",
              "c_no_candidate_diagnostics", "d_logistic_instead_of_neural",
              "e_no_prioritized_query_selection", "f_no_adaptive_repair_selection"):
        assert k in out["ablations"]

    # Unreached budgets explicitly marked status='unreached' (never extrapolated!)
    unreached_corr = [r for r in out["feedback_efficiency_corrections"] if r["status"] == "unreached"]
    unreached_time = [r for r in out["learning_curves_matched_time"] if r["status"] == "unreached"]
    assert len(unreached_corr) >= 4
    assert len(unreached_time) >= 4
    assert all(r["neural"] is None for r in unreached_corr)

    # Paired source-mosaic cluster bootstrap & H1-H6 + n=2 small-cluster caveat
    h = out["hypotheses_H1_H6"]
    assert h["H1_reclaim_vs_best_non_feedback"]["paired_mean_iou"]["n_resamples"] == 2000
    assert h["H1_reclaim_vs_best_non_feedback"]["paired_mean_iou"]["n_clusters"] == 2
    assert h["H5_cross_mosaic_consistency"]["small_cluster_caveat"] is not None


def test_4_detector_33_run_manifest_and_resolution_study():
    """Verify 33-run manifest, strict C3==C0 control, partition safety, and resolution GSD/input-size separation."""
    canon = PART.load_canonical()
    dev_tiles = sorted(canon.bucket("cowc_feedback_pool")["tiles"])
    base_train = dev_tiles[:10]
    recovered_extra = dev_tiles[10:14]
    val_items = ["Vaihingen_ISPRS_TOP_Mosaic_09cm_scaled_15cm_Gray_patch_0_0"]

    man = EXP.build_33_run_manifest(base_train, recovered_extra, val_items)
    assert man["total_primary_runs"] == 33
    assert man["n_cowc_runs"] == 15 and man["n_eagle_runs"] == 18
    assert man["training_authorized"] is False
    assert man["exports"]["COWC"]["C3"]["train"] == man["exports"]["COWC"]["C0"]["train"]
    assert man["exports"]["COWC"]["C4"]["n_train_images"] == man["exports"]["COWC"]["C3"]["n_train_images"] + 4

    # Leakage fail-closed: Utah or sealed Potsdam cannot enter training
    utah_tile = sorted(canon.bucket("cowc_reference_utah")["tiles"])[0]
    with pytest.raises(PART.PartitionViolation):
        EXP.build_33_run_manifest([utah_tile], [], val_items)
    with pytest.raises((PART.SealedAccessError, PART.PartitionViolation)):
        EXP.build_33_run_manifest(["Potsdam_ISPRS_top_potsdam_2_10_RGB_patch_0_0"], [], val_items)

    # Resolution study: anti-aliased GSD downsampling works, upsampling fails closed
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    obbs = [[100.0, 200.0, 30.0, 14.0, 0.5]]
    deg, sobbs, sc = RES.degrade_tile_to_gsd(img, obbs, native_gsd_cm=15.0, target_gsd_cm=30.0)
    assert deg.shape == (256, 256, 3) and abs(sc - 0.5) < 1e-6
    assert abs(sobbs[0][0] - 50.0) < 1e-6 and abs(sobbs[0][2] - 15.0) < 1e-6 and abs(sobbs[0][4] - 0.5) < 1e-6
    with pytest.raises(ValueError, match="Physical upsampling forbidden"):
        RES.degrade_tile_to_gsd(img, obbs, native_gsd_cm=25.0, target_gsd_cm=15.0)

    rman = RES.build_resolution_manifest()
    assert rman["computational_input_sizes_px"] == [256, 384, 480, 512, 544, 640, 768, 1024]
    assert rman["physical_gsd_cm"] == [15, 30, 60]
    # EAGLE 25cm domain must NOT include 15cm cells
    eagle_gsds = {c["physical_gsd_cm"] for c in rman["grid"] if c["dataset"] == "EAGLE"}
    assert eagle_gsds == {30, 60}


def test_5_fail_closed_log_integrity_validation(tmp_path, monkeypatch):
    _ensure_synthetic_images(monkeypatch, tmp_path)
    """Fail-closed checks: broken hash chain, canonical mismatch, dangling supersedes, iaa_repeat p1, malformed JSON."""
    ag = AgentV3("cowc_reference_utah", "R1", workdir=tmp_path, use_sam=False)
    tid = sorted(ag.tiles)[0]
    ag.add_independent_ref(tid, [100.0, 100.0, 30.0, 14.0, 0.1], timing={"human_decision_ms": 1000, "human_editing_ms": 1000})
    p = ag.log.path

    # Valid log passes
    recs, summary = validate_log_file(p, expected_bucket="cowc_reference_utah", expected_pass_id="p1")
    assert summary["valid"] is True and summary["v3_3_records"] == 1

    # Tampered hash fails closed
    bad_hash = tmp_path / "bad_hash.jsonl"
    r0 = dict(recs[0], note="tampered")
    bad_hash.write_text(json.dumps(r0) + "\n")
    with pytest.raises(LogIntegrityError, match="hash mismatch"):
        validate_log_file(bad_hash)

    # Dangling supersedes fails closed
    bad_sup = tmp_path / "bad_sup.jsonl"
    fl = FeedbackLog(bad_sup)
    body = {k: v for k, v in recs[0].items() if k not in ("seq", "prev_hash", "hash")}
    fl.append(dict(body, supersedes=99))
    with pytest.raises(LogIntegrityError, match="invalid supersedes"):
        validate_log_file(bad_sup)

    # iaa_repeat as p1 fails closed
    with pytest.raises(LogIntegrityError, match="iaa_repeat"):
        validate_log_records([], expected_bucket="iaa_repeat", expected_pass_id="p1")

    # Malformed JSON fails closed
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json\n")
    with pytest.raises(LogIntegrityError, match="malformed JSON"):
        validate_log_file(bad_json)
