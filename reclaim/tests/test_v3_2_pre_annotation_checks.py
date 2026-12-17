"""RECLAIM v3.2 pre-annotation checks ([t656u]): automated verification of all 10 final checks
while preserving manifests/canonical_partitions.json (v3.1-lock-1) and partitions.py unchanged."""
import hashlib, json, socket, urllib.error, urllib.request
from pathlib import Path
import numpy as np
import pytest
from tests.test_v3_system import dev_agent, ref_agent, synth_tiles

ROOT = Path(__file__).resolve().parents[1]


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _call(port, path, tok, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"X-Reclaim-Token": tok, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read()
        return json.loads(b) if r.headers["Content-Type"].startswith("application/json") else b


# ------------------------------------------------------------------ Check 1, 2, 6, 8, 10: freeze amendment
def test_check_1_2_6_8_10_v3_2_freeze_amendment_and_canonical_unchanged():
    import partitions as P
    # Canonical partition manifest is strictly preserved byte-for-byte
    assert P.load_canonical().sha256 == "faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12"
    p = ROOT / "manifests/reclaim_v3_2_freeze.json"
    h = (ROOT / "manifests/reclaim_v3_2_freeze.sha256").read_text().split()[0]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    A = json.loads(p.read_text())

    # Check 1: 33 primary detector runs (C0-C4 + E0-E5 x 3 paired seeds) + separate image-recovery control
    m = A["check_1_detector_comparison_matrix"]
    assert list(m["cowc_conditions"]) == ["C0", "C1", "C2", "C3", "C4"]
    assert list(m["eagle_conditions"]) == ["E0", "E1", "E2", "E3", "E4", "E5"]
    assert m["paired_seeds"] == [0, 1, 2] and m["total_primary_runs"] == 33
    assert "C4 vs C3" in m["image_recovery_controls"]["cowc_image_recovery_contribution"]
    assert m["detector_training_status"].startswith("NOT AUTHORIZED")

    # Check 2: AP75 restored alongside AP50 and AP50:95
    assert A["check_2_primary_detector_localization_metrics"]["primary_metrics"] == ["AP50", "AP75", "AP50:95"]

    # Check 6: H1-H6 statistical endpoints, comparators, matched budgets, mosaic CI, density strata
    h6 = A["check_6_statistical_endpoints_and_ci_H1_H6"]
    assert list(h6["hypotheses"]) == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert h6["density_stratification"] == ["sparse(<10)", "medium(10-39)", "dense(>=40)"]
    for k, v in h6["hypotheses"].items():
        assert {"endpoint", "comparator", "matched_budget", "decision_rule"} <= set(v), k

    # Check 8: offline-reconstructible ablations + separate randomized sessions explicitly distinguished
    ab = A["check_8_ablation_reconstructibility"]
    assert len(ab["offline_reconstructible_from_saved_logs"]) >= 7
    assert any("binary_verification" in s for s in ab["requires_separate_randomized_sessions"])
    assert any("conventional_inspection" in s for s in ab["requires_separate_randomized_sessions"])

    # Check 10: exact 8-size computational resolution sweep + simulated physical GSD protocol
    res = A["check_10_resolution_sweep_and_gsd_protocol"]
    assert res["computational_input_resolution_sweep_px"] == [256, 384, 480, 512, 544, 640, 768, 1024]
    assert res["n_computational_sizes"] == 8
    assert res["simulated_physical_gsd_degradation"]["target_gsd_cm"] == [15, 30, 60]

    # Authorization governance
    auth = A["authorization_status"]
    assert auth["pilot_usability_8_tiles"].startswith("AUTHORIZED")
    assert auth["eagle_muc_region"].startswith("EXCLUDED")
    assert auth["eagle_dev_calibration_57_and_dev_validation_24"].startswith("LOCKED")
    assert auth["detector_training"] == "NOT AUTHORIZED"

    # Every code hash in v3.2 matches disk
    for f, ch in A["code_sha256"].items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == ch, f


# ------------------------------------------------------------------ Check 2 & 3: AP75 + 5 evaluation endpoints
def test_check_2_3_polygon_ap75_and_five_evaluation_endpoints():
    from evaluation.complete_image import (
        PRIMARY_DETECTOR_METRICS,
        aggregate,
        complete_image_metrics,
        detector_polygon_ap_suite,
        incorrect_acceptance_from_decisions,
    )
    assert PRIMARY_DETECTOR_METRICS == ("AP50", "AP75", "AP50:95")

    # Tight box (IoU ~ 1.0) vs loose box (IoU ~ 0.60): AP50=1.0, AP75=0.0 on loose box
    ref = {"t1": [[50.0, 50.0, 30.0, 12.0, 0.0]]}
    tight = {"t1": [([50.0, 50.0, 30.0, 12.0, 0.0], 0.9)]}
    loose = {"t1": [([50.0, 50.0, 36.0, 15.0, 0.0], 0.9)]}  # area ratio 360 / 540 = 0.667 -> passes 0.50, fails 0.75
    st = detector_polygon_ap_suite(tight, ref)
    sl = detector_polygon_ap_suite(loose, ref)
    assert st["AP50"] == 1.0 and st["AP75"] == 1.0 and st["AP50:95"] == 1.0
    assert sl["AP50"] == 1.0 and sl["AP75"] == 0.0 and 0.3 < sl["AP50:95"] < 0.5

    # Explicit 5 evaluation endpoints
    refs = [[10, 10, 30, 12, 0], [100, 100, 30, 12, 0], [200, 200, 30, 12, 0]]
    perfect = complete_image_metrics(refs, refs)
    assert perfect["complete_tile_recovery"] is True
    assert perfect["complete_tile_recovery_strict"] is True
    assert perfect["annotation_coverage"] == 1.0
    assert perfect["fn_missing"] == 0 and perfect["missing_rate"] == 0.0
    assert perfect["duplicates"] == 0 and perfect["duplicate_rate"] == 0.0
    assert perfect["incorrect_acceptance_label_rate"] == 0.0

    imperfect = complete_image_metrics(
        [[10, 10, 30, 12, 0], [11, 10, 30, 12, 0], [100, 101, 30, 12, 0]], refs
    )
    assert imperfect["complete_tile_recovery"] is False
    assert abs(imperfect["annotation_coverage"] - 2 / 3) < 1e-9
    assert imperfect["fn_missing"] == 1 and abs(imperfect["missing_rate"] - 1 / 3) < 1e-9
    assert imperfect["duplicates"] == 1 and abs(imperfect["duplicate_rate"] - 1 / 3) < 1e-9
    assert abs(imperfect["incorrect_acceptance_label_rate"] - 1 / 3) < 1e-9

    agg = aggregate([perfect, imperfect])
    assert agg["complete_tile_recovery_count"] == 1 and agg["complete_tile_recovery_rate"] == 0.5

    # Decision-level incorrect acceptance
    recs = [
        {"tile_id": "t1", "obj": 0, "decision": "approve_candidate", "final_obb": [50, 50, 30, 12, 0]},
        {"tile_id": "t1", "obj": 1, "decision": "keep_original", "final_obb": [50, 50, 36, 15, 0]},
        {"tile_id": "t1", "obj": 2, "decision": "manual_correction", "final_obb": [10, 10, 30, 12, 0]},
    ]
    ref_map = {("t1", 0): [50, 50, 30, 12, 0], ("t1", 1): [50, 50, 30, 12, 0], ("t1", 2): [10, 10, 30, 12, 0]}
    ia = incorrect_acceptance_from_decisions(recs, ref_map, iou_thr=0.70, secondary_thr=0.50)
    assert ia["n_accepted_evaluated"] == 2
    assert ia["incorrect_acceptances_primary"] == 1 and ia["incorrect_acceptance_rate_primary"] == 0.5
    assert ia["incorrect_acceptances_secondary"] == 0


# ------------------------------------------------------------------ Check 4: randomized timed protocol arms
def test_check_4_randomized_timed_protocol_arms_and_conventional_baseline(tmp_path):
    from agent.core_v3 import AgentV3, BlindedViolation, load_protocol_arms
    from gui.server_v3 import serve_v3

    arms = load_protocol_arms()
    assert arms["disjoint_verified"] is True and arms["n_total_tiles"] == 18
    sets = [set(arms["arms"][a]["tiles"]) for a in ("binary_verification", "complete_correction", "conventional_inspection")]
    assert all(len(s) == 6 for s in sets)
    assert len(sets[0] | sets[1] | sets[2]) == 18  # strictly disjoint

    # Blinded buckets refuse protocol arms
    with pytest.raises(BlindedViolation):
        AgentV3("cowc_reference_utah", "R1", workdir=tmp_path / "wd_bad", use_sam=False,
                tiles=ref_agent(tmp_path).tiles, protocol_arm="binary_verification")

    # Binary verification arm: blocks manual_correction, allows reject_candidate + approve_candidate
    t_bin = synth_tiles(tmp_path, [("cowc15__Toronto_ISPRS_03553_patch_0_0", "Toronto_ISPRS", "Toronto_ISPRS_03553", "cowc_dev_feedback", 3)])
    ab = AgentV3("cowc_feedback_pool", "ARM_BIN", workdir=tmp_path / "wd_bin", use_sam=False, tiles=t_bin, protocol_arm="binary_verification")
    tid = sorted(ab.tiles)[0]
    with pytest.raises(ValueError):
        ab.decide(tid, 0, "manual_correction", obb=[40, 50, 30, 12, 0], timing={"active_ms": 5000})
    r1 = ab.decide(tid, 0, "reject_candidate", timing={"active_ms": 1200, "t_decide_ms": 1200, "t_edit_ms": 0})
    assert r1["decision"] == "reject_candidate" and r1["trainable"] is False
    r2 = ab.decide(tid, 1, "approve_candidate", timing={"active_ms": 1100, "t_decide_ms": 1100, "t_edit_ms": 0})
    assert r2["decision"] == "approve_candidate" and ab.log.records[-1]["protocol_arm"] == "binary_verification"

    # Conventional inspection arm: hides RECLAIM candidates/proposals/policy, allows raw VS inspection/editing
    t_conv = synth_tiles(tmp_path, [("cowc15__Toronto_ISPRS_03559_patch_0_0", "Toronto_ISPRS", "Toronto_ISPRS_03559", "cowc_dev_feedback", 3)])
    port = _port()
    httpd, ac, tok = serve_v3(port, "cowc_feedback_pool", "ARM_CONV", use_sam=False, workdir=tmp_path / "wd_conv",
                              block=False, tiles=t_conv, prefetch=False, protocol_arm="conventional_inspection")
    try:
        s = _call(port, "/api/v3/session", tok)
        assert s["protocol_arm"] == "conventional_inspection" and s["conventional"] is True and s["policy"] is None
        tid_c = sorted(ac.tiles)[0]
        with pytest.raises(urllib.error.HTTPError) as e:
            _call(port, f"/api/v3/candidates?tile={tid_c}&obj=0", tok)
        assert e.value.code == 403
        tv = _call(port, f"/api/v3/tile?tile={tid_c}", tok)
        assert tv["conventional"] is True and tv["policy"] is None
        assert all("original_obb" in o and "proposed" not in o and "f" not in o for o in tv["objects"])
        d1 = _call(port, "/api/v3/decide", tok, {"tile": tid_c, "obj": 0, "decision": "keep_original", "timing": {"active_ms": 1800}})
        assert d1["trainable"] is False
        d2 = _call(port, "/api/v3/decide", tok, {"tile": tid_c, "obj": 1, "decision": "manual_correction",
                                                 "obb": [85, 50, 30, 12, 0.3], "timing": {"active_ms": 7400, "t_decide_ms": 2000, "t_edit_ms": 5400}})
        assert d2["trainable"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()


# ------------------------------------------------------------------ Check 5: point-free blinded reference + logged overlay
def test_check_5_blinded_reference_point_free_and_logged_overlay(tmp_path):
    from agent.core_v3 import AgentV3
    from gui.server_v3 import serve_v3

    tiles = ref_agent(tmp_path).tiles
    port = _port()
    httpd, agent, tok = serve_v3(port, "cowc_reference_utah", "R1", use_sam=False, workdir=tmp_path / "wd_pf",
                                 block=False, tiles=tiles, prefetch=False)
    try:
        tid = sorted(agent.tiles)[0]
        tv0 = _call(port, f"/api/v3/tile?tile={tid}", tok)
        assert tv0["point_free_initial"] is True and tv0["overlay_visible"] is False and tv0["overlay_ever_shown"] is False

        # Draw an independent unanchored box BEFORE showing original COWC points
        r_pre = _call(port, "/api/v3/add_independent_ref", tok,
                      {"tile": tid, "obb": [40.5, 50.2, 30.0, 12.0, 0.05], "timing": {"active_ms": 5200}})
        assert r_pre["annotation_phase"] == "pre_overlay_independent"

        # Toggle original COWC points ON for completeness audit -> must be logged with pre-overlay count
        ov_on = _call(port, "/api/v3/overlay_event", tok, {"tile": tid, "visible": True, "timing": {"active_ms": 5500}})
        assert ov_on["decision"] == "point_overlay_shown" and ov_on["overlay_visible"] is True and ov_on["n_boxes_before_overlay"] == 1

        # Draw a box AFTER overlay was shown -> tagged post_overlay_audit, still unanchored
        r_post = _call(port, "/api/v3/add_independent_ref", tok,
                       {"tile": tid, "obb": [85.0, 50.0, 30.0, 12.0, 0.3], "timing": {"active_ms": 4800}})
        assert r_post["annotation_phase"] == "post_overlay_audit"

        # Toggle overlay OFF and complete tile point-free
        ov_off = _call(port, "/api/v3/overlay_event", tok, {"tile": tid, "visible": False, "timing": {"active_ms": 200}})
        assert ov_off["decision"] == "point_overlay_hidden" and ov_off["overlay_visible"] is False

        comp = _call(port, "/api/v3/complete_tile", tok, {"tile": tid, "timing": {"active_ms": 100}, "allow_point_free": True})
        assert comp["tile"]["complete"] is True

        # Verify hash-chained log provenance & non-anchored center
        indep_recs = [r for r in agent.log.records if r["decision"] == "add_independent_ref"]
        assert len(indep_recs) == 2
        assert [r["annotation_phase"] for r in indep_recs] == ["pre_overlay_independent", "post_overlay_audit"]
        assert all(r["center_anchored_to_cowc_dot"] is False for r in indep_recs)
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Restart replays overlay state and independent boxes identically
    b = AgentV3("cowc_reference_utah", "R1", workdir=tmp_path / "wd_pf", use_sam=False, tiles=ref_agent(tmp_path).tiles)
    assert b.overlay_ever_shown[tid] is True and b.overlay_shown[tid] is False and b.overlay_toggles[tid] == 2
    assert tid in b.complete


# ------------------------------------------------------------------ Check 7: VS LR output vs placeholders vs RECLAIM
def test_check_7_vs_lr_outputs_separated_from_placeholders_and_reclaim(tmp_path):
    from agent.core_v3 import classify_baseline_provenance

    assert classify_baseline_provenance({"baseline_source": "lr_matched"}) == "raw_vs_lr"
    assert classify_baseline_provenance({"baseline_source": "lr_unmatched_obb"}) == "raw_vs_lr"
    assert classify_baseline_provenance({"baseline_source": "lr_dropped_placeholder"}) == "reconstructed_placeholder"
    assert classify_baseline_provenance({"baseline_source": "missing_vehicle_added"}) == "reclaim_bugfixed"

    man = json.loads((ROOT / "manifests/cowc_v3_staged_manifest.json").read_text())
    assert man["lr_variant"] == "VS"
    counts = {"raw_vs_lr": 0, "reconstructed_placeholder": 0, "reclaim_bugfixed": 0}
    for t in man["allocated_tiles"].values():
        for o in t["objects"]:
            counts[classify_baseline_provenance(o)] += 1
    assert counts["raw_vs_lr"] == 2789 and counts["reconstructed_placeholder"] == 61 and counts["reclaim_bugfixed"] == 0

    a = dev_agent(tmp_path)
    tid = sorted(a.tiles)[0]
    a.decide(tid, 0, "manual_correction", obb=[40, 50, 30, 12, 0.0], timing={"active_ms": 3000})
    rec = a.log.records[-1]
    assert rec["baseline_provenance"] == "raw_vs_lr"
    assert rec["original_obb"] != rec["final_obb"]  # raw original_obb preserved verbatim alongside RECLAIM correction


# ------------------------------------------------------------------ Check 9: candidate/cache isolation from reference geometry
def test_check_9_candidate_generation_and_caches_cannot_expose_reference_geometry(tmp_path):
    from agent.core_v3 import ACTION_LIST, BlindedViolation

    b = ref_agent(tmp_path)
    tid = sorted(b.tiles)[0]
    # Blinded session never creates a candidate cache dir or writes cache files
    assert not b.cache_dir.exists()
    assert b.f_estimate(tid, 0) is None
    with pytest.raises(BlindedViolation):
        b.candidates(tid, 0)
    assert not b.cache_dir.exists()
    assert not (tmp_path / "wd/gui/session/v3_cache/cowc_feedback_pool").exists()

    # Even when offline evaluation calls _object_features(), tile["reference"] has ZERO effect on candidates or diagnostics
    b.tiles[tid]["reference"] = None
    out1, x1, s1 = b._object_features(tid, 0, ACTION_LIST)
    b.tiles[tid]["reference"] = [[999.0, 999.0, 100.0, 50.0, 1.234]]
    out2, x2, s2 = b._object_features(tid, 0, ACTION_LIST)
    assert out1 == out2 and x1 == x2 and s1 == s2


# ------------------------------------------------------------------ Pre-pilot [t657u] Check 1: 18-tile exclusion & record handling
def test_prepilot_1_standard_session_excludes_18_arm_tiles_and_isolates_partial_conventional(tmp_path):
    from agent.core_v3 import AgentV3, load_protocol_arms
    import experiments.v3.eval_human_rounds as E

    arms = load_protocol_arms()
    arm_names = {n for a in arms["arms"].values() for n in a["tiles"]}
    assert len(arm_names) == 18

    # Standard session on canonical cowc_feedback_pool excludes the 18 arm tiles -> 77 non-overlapping tiles
    std = AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / "wd_std", use_sam=False)
    assert len(std.tiles) == 77 and std.excluded_protocol_arm_tiles == 18
    assert arm_names.isdisjoint({t["name"] for t in std.tiles.values()})

    # Partial binary and conventional inspection records are tagged non-trainable and skipped by load_dev()
    wd = tmp_path / "wd_mix"
    t_bin = synth_tiles(tmp_path, [("cowc15__Toronto_ISPRS_03553_patch_0_0", "Toronto_ISPRS", "Toronto_ISPRS_03553", "cowc_dev_feedback", 2)])
    ab = AgentV3("cowc_feedback_pool", "ARM_H1_1_BINA", workdir=wd, use_sam=False, tiles=t_bin, protocol_arm="binary_verification", arm_half=1)
    tid_b = sorted(ab.tiles)[0]
    rb = ab.decide(tid_b, 0, "approve_candidate", timing={"active_ms": 1000})
    assert rb["trainable"] is False and ab.log.records[-1]["supervision_type"] == "partial_binary_only"

    t_conv = synth_tiles(tmp_path, [("cowc15__Toronto_ISPRS_03559_patch_0_0", "Toronto_ISPRS", "Toronto_ISPRS_03559", "cowc_dev_feedback", 2)])
    ac = AgentV3("cowc_feedback_pool", "ARM_H1_3_CONV", workdir=wd, use_sam=False, tiles=t_conv, protocol_arm="conventional_inspection", arm_half=1)
    tid_c = sorted(ac.tiles)[0]
    rc = ac.decide(tid_c, 0, "keep_original", timing={"active_ms": 1500})
    assert rc["trainable"] is False and ac.log.records[-1]["supervision_type"] == "conventional_baseline"

    t_std = synth_tiles(tmp_path, [("cowc15__Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001_patch_0_0", "Selwyn_LINZ", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001", "cowc_dev_feedback", 2)])
    astd = AgentV3("cowc_feedback_pool", "R1", workdir=wd, use_sam=False, tiles=t_std, protocol_arm="standard")
    tid_s = sorted(astd.tiles)[0]
    rs = astd.decide(tid_s, 0, "manual_correction", obb=[40, 50, 30, 12, 0.0], timing={"active_ms": 6000})
    assert rs["trainable"] is True and astd.log.records[-1]["supervision_type"] == "complete_correction"

    dev = E.load_dev(wd / "logs/v3")
    assert len(dev) == 1 and dev[0]["protocol_arm"] == "standard"
    by_arm = E.load_protocol_arm_logs(wd / "logs/v3")
    assert len(by_arm["binary_verification"]) == 1 and len(by_arm["conventional_inspection"]) == 1


# ------------------------------------------------------------------ Pre-pilot [t657u] Check 2: frozen v3_init, 403 policy update, ABCCBA, independent metrics
def test_prepilot_2_frozen_policy_blocked_updates_abccba_and_independent_metrics(tmp_path):
    from agent.core_v3 import AgentV3, PolicyLeakError, frozen_init_artifact_sha, load_protocol_arms
    from evaluation.complete_image import point_level_completeness_metrics
    from gui.server_v3 import serve_v3

    # First create an updated ACTIVE.json policy v3_r1 in wd
    wd = tmp_path / "wd_pol"
    t_dev = synth_tiles(tmp_path, [("cowc15__Toronto_ISPRS_03553_patch_0_0", "Toronto_ISPRS", "Toronto_ISPRS_03553", "cowc_dev_feedback", 3)])
    astd = AgentV3("cowc_feedback_pool", "R1", workdir=wd, use_sam=False, tiles=t_dev)
    tid = sorted(astd.tiles)[0]
    astd.decide(tid, 0, "keep_original", timing={"active_ms": 1000})
    meta = astd.policy_update("smoke update")
    assert meta["version"] == "v3_r1" and (wd / "agent/policy/v3_versions/ACTIVE.json").exists()

    # All 3 timed arms MUST ignore ACTIVE.json, pin frozen v3_init, and return HTTP 403 on POST /api/v3/policy/update
    v3_init_sha = frozen_init_artifact_sha()["v3_init_neural.pt"]
    for arm in ("binary_verification", "complete_correction", "conventional_inspection"):
        port = _port()
        httpd, ag, tok = serve_v3(port, "cowc_feedback_pool", f"ARM_{arm[:4]}", use_sam=False, workdir=wd,
                                  block=False, prefetch=False, protocol_arm=arm, arm_half=1)
        try:
            assert ag.neural.version == "v3_init"
            assert ag.frozen_policy_sha256 == v3_init_sha
            assert len(ag.tiles) == 3  # Half 1 has exactly 3 tiles
            assert ag.session_order_index in (1, 2, 3)
            with pytest.raises(PolicyLeakError):
                ag.policy_update("forbidden during arm")
            with pytest.raises(urllib.error.HTTPError) as e:
                _call(port, "/api/v3/policy/update", tok, {"note": "forbidden"})
            assert e.value.code == 403
        finally:
            httpd.shutdown()
            httpd.server_close()

    # Verify ABCCBA counterbalanced schedule: 6 sessions, mean serial position 3.5 for every arm, disjoint halves
    arms = load_protocol_arms()
    sched = arms["counterbalancing"]["schedule"]
    assert len(sched) == 6
    for arm in ("binary_verification", "complete_correction", "conventional_inspection"):
        pos = [s["session_order_index"] for s in sched if s["arm"] == arm]
        assert len(pos) == 2 and abs(sum(pos) / 2.0 - 3.5) < 1e-9
        h1, h2 = set(arms["arms"][arm]["half_1_tiles"]), set(arms["arms"][arm]["half_2_tiles"])
        assert len(h1) == 3 and len(h2) == 3 and h1.isdisjoint(h2)

    # Objective point-level completeness audit against COWC dots (independent of human approvals)
    pm = point_level_completeness_metrics(
        [[10, 10, 30, 12, 0], [12, 11, 30, 12, 0], [100, 100, 30, 12, 0]],
        [[10, 10], [100, 100], [200, 200]],
    )
    assert pm["matched"] == 2 and pm["missing_dots"] == 1 and pm["duplicate_preds"] == 1


# ------------------------------------------------------------------ Pre-pilot [t657u] Check 3: iaa_repeat isolation
def test_prepilot_3_iaa_repeat_is_isolated_and_cannot_overwrite_reference(tmp_path):
    from agent.core_v3 import AgentV3
    import experiments.v3.eval_human_rounds as E

    wd = tmp_path / "wd_iaa"
    utah_tid = "cowc15__Utah_AGRC_12TVL180140_patch_0_0"
    t1 = synth_tiles(tmp_path, [(utah_tid, "Utah_AGRC", "Utah_AGRC_12TVL180140", "cowc_eval_cross_domain", 2)])

    # Original Pass-1 reference annotation
    ref = AgentV3("cowc_reference_utah", "R1", workdir=wd, use_sam=False, tiles=t1)
    ref.add_independent_ref(utah_tid, [40.0, 50.0, 30.0, 12.0, 0.0], timing={"active_ms": 4000})
    ref.complete_tile(utah_tid, timing={"active_ms": 100}, allow_point_free=True)
    orig_log = wd / "logs/v3/cowc_reference_utah/R1__p1.jsonl"
    orig_sha_before = hashlib.sha256(orig_log.read_bytes()).hexdigest()

    # iaa_repeat forbids pass_id='p1'
    with pytest.raises(ValueError):
        AgentV3("iaa_repeat", "IAA1", workdir=wd, use_sam=False, pass_id="p1",
                tiles=synth_tiles(tmp_path, [(utah_tid, "Utah_AGRC", "Utah_AGRC_12TVL180140", "cowc_eval_cross_domain", 2)]))

    # Annotate the exact SAME tile_id in iaa_repeat with completely different coordinates
    iaa = AgentV3("iaa_repeat", "IAA1", workdir=wd, use_sam=False,
                  tiles=synth_tiles(tmp_path, [(utah_tid, "Utah_AGRC", "Utah_AGRC_12TVL180140", "cowc_eval_cross_domain", 2)]))
    assert iaa.log.path.parent.name == "iaa_repeat" and iaa.pass_id == "iaa_repeat"
    iaa.add_independent_ref(utah_tid, [99.0, 99.0, 28.0, 11.0, 0.5], timing={"active_ms": 4100})
    iaa.complete_tile(utah_tid, timing={"active_ms": 100}, allow_point_free=True)

    # Original reference log is BYTE-IDENTICAL after iaa_repeat
    assert hashlib.sha256(orig_log.read_bytes()).hexdigest() == orig_sha_before

    # load_reference for cowc_reference_utah returns strictly Pass-1 boxes and never merges iaa_repeat
    loaded = E.load_reference(wd / "logs/v3", "cowc_reference_utah", pass_id="p1")
    assert len(loaded[utah_tid]["added"]) == 1 and loaded[utah_tid]["added"][0][0] == 40.0
    with pytest.raises(ValueError):
        E.load_reference(wd / "logs/v3", "iaa_repeat", pass_id="p1")
