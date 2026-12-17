"""RECLAIM v3.1 partition lock ([t655u]): the 7 invariants Bridgit required before human annotation resumes.

  1. held-out mosaics cannot enter feedback mode
  2. reference annotations cannot update the repair policy (direct, replay, cached features, procedural memory)
  3. sealed imagery cannot be loaded without authorization (no override exists)
  4. restarting the GUI preserves partition integrity
  5. every exported dataset respects the canonical manifest
  6. existing feedback can be reconstructed without repeating annotation work (quarantine honoured)
  7. the live GUI uses the correct evaluated neural ranker
"""
import hashlib, json, os, shutil, socket, subprocess, sys, urllib.request
from pathlib import Path
from types import SimpleNamespace
import pytest
from test_v3_system import synth_tiles

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DEV = ["Toronto_ISPRS_03553", "Toronto_ISPRS_03559", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0003"]
WITHIN = ["Toronto_ISPRS_03747", "Selwyn_LINZ_Selwyn_BX22_Tile_LEFT_15cm_0004"]
LEFT4 = "Selwyn_LINZ_Selwyn_BX22_Tile_LEFT_15cm_0004"


def canon():
    import partitions as P
    return P.load_canonical()


def utah():
    return canon().partitions["cowc_eval_cross_domain"]["source_mosaics"]


def port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def get(p, path, tok):
    req = urllib.request.Request(f"http://127.0.0.1:{p}{path}", headers={"X-Reclaim-Token": tok})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def post(p, path, tok, body):
    req = urllib.request.Request(f"http://127.0.0.1:{p}{path}", data=json.dumps(body).encode(),
                                 headers={"X-Reclaim-Token": tok, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def dev_tiles(tmp, mosaics=DEV[:2]):
    return synth_tiles(tmp, [(f"cowc15__{m}_patch_0_{512 * k}", m.split("_")[0] + ("_ISPRS" if m.startswith("Toronto") else "_LINZ"), m, None, 4)
                             for k, m in enumerate(mosaics)])


# ---------------------------------------------------------------------------------------------- canonical manifest
def test_canonical_manifest_is_verified_complete_and_disjoint():
    import partitions as P
    c = canon()
    assert c.sha256 == P.CANONICAL_SHA256 == (ROOT / "manifests/canonical_partitions.sha256").read_text().split()[0]
    assert hashlib.sha256((ROOT / "manifests/canonical_partitions.json").read_bytes()).hexdigest() == c.sha256
    parts = c.partitions
    assert parts["cowc_dev_feedback"]["source_mosaics"] == DEV
    assert parts["cowc_eval_within_domain"]["source_mosaics"] == WITHIN
    assert len(parts["cowc_eval_cross_domain"]["source_mosaics"]) == 9 and all(m.startswith("Utah_AGRC") for m in utah())
    assert any("Vaihingen" in m for m in parts["cowc_detector_dev_val"]["source_mosaics"])
    assert parts["sealed_final_eval"]["eagle_excluded_previously_accessed_geo_groups"] == ["MUC_region"]
    sets = [set(p.get("source_mosaics", []) + p.get("source_images", [])) for p in parts.values()]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j]
    staged = json.loads((ROOT / "manifests/cowc_v3_staged_manifest.json").read_text())
    assert sorted(DEV + WITHIN + utah()) == sorted(staged["inventory_by_mosaic"])
    # every frozen bucket tile resolves (by SOURCE MOSAIC) to an allowed partition; pilot only from dev mosaics
    for b, d in c.buckets.items():
        for n in d["tiles"]:
            assert c.partition_of(n) in d["allowed_partitions"], (b, n)
    assert {c.resolve_source(n) for n in c.buckets["pilot_usability"]["tiles"]} <= {m.lower() for m in DEV}
    assert c.buckets["pilot_usability"]["record_partition"] == "pilot_excluded" and not c.buckets["pilot_usability"]["formal_analysis"]
    a = c.data["audit_summary"]
    assert a["exact_duplicate_images"] == 0 and a["near_duplicate_lattice_tiles_across_mosaics"] == 0 and a["geographic_overlap_flagged_pairs"] == 0
    assert a["allocated_overlapping_tile_pairs"] == 0 and a["allocated_tiles_non_lattice"] == 0 and a["allocated_object_ids_unique"]
    assert a["max_same_city_inliers"] < a["geo_flag_threshold_inliers"] < a["min_positive_control_inliers"]


# ---------------------------------------------------------------------------------------------- 1
def test_1_heldout_mosaics_cannot_enter_feedback_mode(tmp_path):
    import partitions as P
    from agent.core_v3 import AgentV3
    c = canon()
    for m in WITHIN + utah():
        for b in ("cowc_feedback_pool", "pilot_usability"):
            with pytest.raises(P.PartitionViolation):
                c.check_session_tile(b, f"{m}_patch_0_0", m, strict_allocation=False)
        with pytest.raises(P.PartitionViolation):      # even an injected (test-harness) tile is refused
            AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / ("w" + m[-6:]), use_sam=False,
                    tiles=synth_tiles(tmp_path, [(f"cowc15__{m}_patch_0_0", "X", m, None, 3)]))
    # a frozen reference tile is refused by name in the feedback bucket
    ref_tile = c.buckets["cowc_reference_within_domain"]["tiles"][0]
    with pytest.raises(P.PartitionViolation):
        c.check_session_tile("cowc_feedback_pool", ref_tile, LEFT4 if LEFT4 in ref_tile else "Toronto_ISPRS_03747")
    # ROOT-CAUSE REGRESSION: the city-level smoke-test manifest put a Selwyn LEFT 0004 tile in cowc_feedback_pool
    smoke = json.loads((ROOT / "quarantine/2026-12-17_box_smoke_test/sample_alloc__city_level_smoke_manifest.json").read_text())
    bad = [n for n in smoke["allocation"]["cowc_feedback_pool"] if LEFT4 in n]
    assert bad
    for n in bad:
        with pytest.raises(P.PartitionViolation):
            c.check_session_tile("cowc_feedback_pool", n, smoke["allocated_tiles"][n]["mosaic"], strict_allocation=False)
    # the staged-manifest override that made it possible is gone (API and CLI); the old bucket name is refused
    with pytest.raises(P.PartitionError):
        AgentV3("cowc_feedback_pool", "R1", staged_manifest=str(tmp_path / "x.json"), workdir=tmp_path / "wd", use_sam=False)
    with pytest.raises(ValueError):
        AgentV3("cowc_reference_heldout_dev_mosaics", "R1", workdir=tmp_path / "wd", use_sam=False)
    r = subprocess.run([PY, "gui/server.py", "--bucket", "cowc_feedback_pool", "--staged-manifest", "x.json"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "unrecognized arguments" in r.stderr
    # the REAL canonical feedback session loads exactly the 95 frozen tiles, all from the 4 dev mosaics
    a = AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / "real", use_sam=False)
    assert a.data_source == "canonical_allocation" and len(a.tiles) == 77 and a.excluded_protocol_arm_tiles == 18
    assert {t["source_image"] for t in a.tiles.values()} == set(DEV)
    assert {t["partition"] for t in a.tiles.values()} == {"cowc_dev_feedback"}
    assert not any(LEFT4 in t or "03747" in t or "Utah" in t for t in a.tiles)


# ---------------------------------------------------------------------------------------------- 2
def test_2_reference_annotations_cannot_update_the_policy(tmp_path):
    import partitions as P
    from agent.core_v3 import AgentV3, PolicyLeakError, assert_trainable, is_trainable, fit_and_save_policy, FeedbackLog
    import experiments.v3.eval_human_rounds as E
    ref = AgentV3("cowc_reference_utah", "R1", workdir=tmp_path / "wd", use_sam=False,
                  tiles=synth_tiles(tmp_path, [(f"cowc15__{utah()[0]}_patch_0_0", "Utah_AGRC", utah()[0], None, 3)]))
    tid = sorted(ref.tiles)[0]
    ref.decide(tid, 0, "reference_obb", obb=[40, 50, 30, 12, 0.0], timing={"active_ms": 3000})
    rec = ref.log.records[-1]
    assert rec["partition"] == "cowc_eval_cross_domain" and not is_trainable(rec)
    with pytest.raises(PolicyLeakError):
        assert_trainable(rec)
    with pytest.raises(PolicyLeakError):
        fit_and_save_policy([rec], tmp_path / "pol")
    with pytest.raises(PolicyLeakError):
        ref.policy_update()
    # a FORGED dev-looking record whose tile comes from a held-out mosaic is still caught (per source mosaic)
    dev = AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / "wd", use_sam=False, tiles=dev_tiles(tmp_path))
    dt = sorted(dev.tiles)[0]
    dev.decide(dt, 0, "keep_original", timing={"active_ms": 1000, "t_decide_ms": 900})
    good = dev.log.records[-1]
    assert good["trainable"] is True
    for m in WITHIN + [utah()[3]]:
        forged = dict(good, source_image=m, tile_name=f"{m}_patch_0_0", tile_id=f"cowc15__{m}_patch_0_0")
        assert not is_trainable(forged)
        with pytest.raises(PolicyLeakError):
            fit_and_save_policy([forged], tmp_path / "pol2")
    # replay path (evaluation harness reading logs): a forged held-out record in the feedback log fails closed
    logdir = tmp_path / "replay"
    fl = FeedbackLog(logdir / "cowc_feedback_pool" / "R1__p1.jsonl")
    body = {k: v for k, v in good.items() if k not in ("seq", "prev_hash", "hash")}
    fl.append(dict(body, source_image=LEFT4, tile_name=f"{LEFT4}_patch_0_0", tile_id=f"cowc15__{LEFT4}_patch_0_0"))
    with pytest.raises(PolicyLeakError):
        E.load_dev(logdir)
    # cached features are segregated per bucket and blinded sessions never compute candidates
    assert dev.cache_dir != ref.cache_dir and dev.cache_dir.name == "cowc_feedback_pool" and ref.cache_dir.name == "cowc_reference_utah"
    # procedural memory (legacy v1/v2 agent): held-out / Utah experiences never reach proposals or policy refits
    from agent.core import Agent
    exps = [{"tile_id": f"lrdir15__{LEFT4}_patch_0_0", "source_image": LEFT4, "feedback_kind": "human"},
            {"tile_id": f"lrdir15__{utah()[1]}_patch_0_0", "source_image": utah()[1], "feedback_kind": "human"},
            {"tile_id": "lrdir15__Toronto_ISPRS_03553_patch_0_0", "source_image": "Toronto_ISPRS_03553", "feedback_kind": "human"},
            {"tile_id": "eagle25__2012-04-26-Muenchen-Tunnel_4K0G0080__0_0", "source_image": "2012-04-26-Muenchen-Tunnel_4K0G0080.JPG", "feedback_kind": "human"}]
    kept = Agent._memory_trainable(SimpleNamespace(memory=SimpleNamespace(all=lambda: exps)))
    assert [e["source_image"] for e in kept] == ["Toronto_ISPRS_03553", "2012-04-26-Muenchen-Tunnel_4K0G0080.JPG"]
    with pytest.raises(P.PartitionError):
        Agent._memory_trainable(SimpleNamespace(memory=SimpleNamespace(all=lambda: [{"tile_id": "Selwyn_LINZ_x", "source_image": "Selwyn_LINZ", "feedback_kind": "human"}])))
    # quarantined records can never train
    q = json.loads((ROOT / "quarantine/QUARANTINE_MANIFEST.json").read_text())
    qrec = json.loads((ROOT / q["entries"][0]["file"]).read_text().splitlines()[0])
    with pytest.raises(P.PartitionViolation):
        canon().assert_policy_trainable(qrec)


# ---------------------------------------------------------------------------------------------- 3
def test_3_sealed_imagery_cannot_be_loaded_without_authorization(tmp_path, monkeypatch):
    import partitions as P
    from staging.lr_output import load_lr_output_dir, SealedDataError
    from experiments.v3.export_detector_lists import build_lists
    c = canon()
    for env in ("RECLAIM_ALLOW_SEALED", "RECLAIM_PARTITION_OVERRIDE", "RECLAIM_CANONICAL_MANIFEST"):
        monkeypatch.setenv(env, "1")
    for s in ("Potsdam_ISPRS_patch_0_0", "COWC_512/test/Columbus_CSUAV_AFRL_patch_0_0.png", "eagle/final_test/x.jpg"):
        with pytest.raises(P.SealedAccessError):
            c.partition_of(s)
        with pytest.raises(P.SealedAccessError):
            build_lists([s], [], "x")
    pend = c.partitions["eagle_pending_authorization"]["images_by_proposed_role"]
    for role in ("dev_calibration", "dev_validation"):
        with pytest.raises(P.PendingAuthorizationError):
            c.partition_of("eagle25__" + pend[role][0].rsplit(".", 1)[0] + "__0_0")
    with pytest.raises(P.PartitionError):          # any EAGLE image not listed (incl. reserved final test) is unknown -> refused
        c.partition_of("eagle25__2099-01-01-Somewhere-unlisted__0_0")
    d = tmp_path / "sealed"; (d / "images").mkdir(parents=True); (d / "labels").mkdir()
    (d / "images" / "Potsdam_ISPRS_patch_0_0.png").write_bytes(b"x"); (d / "labels" / "Potsdam_ISPRS_patch_0_0.txt").write_text("")
    with pytest.raises(SealedDataError):
        load_lr_output_dir(d)
    # no override exists: no CLI flag, env var or alternate manifest path
    import re
    h = subprocess.run([PY, "gui/server.py", "--help"], cwd=ROOT, capture_output=True, text=True).stdout.lower()
    opts = set(re.findall(r"(--[a-z][a-z0-9-]+)", h))
    assert "--bucket" in opts and not [o for o in opts if any(k in o for k in ("manifest", "sealed", "override", "partition", "authoriz", "unseal"))]
    src = (ROOT / "partitions.py").read_text() + (ROOT / "agent/core_v3.py").read_text() + (ROOT / "gui/server_v3.py").read_text()
    assert "os.environ" not in src and "getenv" not in src
    bad = tmp_path / "canonical_partitions.json"; shutil.copy(ROOT / "manifests/canonical_partitions.json", bad)
    shutil.copy(ROOT / "manifests/canonical_partitions.sha256", tmp_path / "canonical_partitions.sha256")
    bad.write_text(bad.read_text().replace('"Toronto_ISPRS_03747"', '"Toronto_ISPRS_03747X"', 1))
    with pytest.raises(P.PartitionError):          # tampered manifest fails its sidecar check
        P.load_canonical(bad)


# ---------------------------------------------------------------------------------------------- 4
def test_4_gui_restart_preserves_partition_integrity(tmp_path):
    import partitions as P
    from gui.server_v3 import serve_v3
    from agent.core_v3 import AgentV3, FeedbackLog
    tiles = dev_tiles(tmp_path, DEV)
    p1 = port(); h, ag, tok = serve_v3(p1, "cowc_feedback_pool", "R1", use_sam=False, workdir=tmp_path / "wd", block=False, tiles=tiles, prefetch=False)
    try:
        tid = sorted(ag.tiles)[0]
        post(p1, "/api/v3/decide", tok, {"tile": tid, "obj": 0, "decision": "keep_original", "timing": {"active_ms": 1200}})
        post(p1, "/api/v3/add_missing", tok, {"tile": tid, "obb": [200, 200, 30, 12, 0.0], "timing": {"active_ms": 900}})
        s1 = get(p1, "/api/v3/session", tok)
    finally:
        h.shutdown(); h.server_close()
    p2 = port(); h2, ag2, tok2 = serve_v3(p2, "cowc_feedback_pool", "R1", use_sam=False, workdir=tmp_path / "wd", block=False, tiles=dev_tiles(tmp_path, DEV), prefetch=False)
    try:
        s2 = get(p2, "/api/v3/session", tok2)
        assert s2["records"] == s1["records"] == 2 and s2["canonical"]["sha256"] == s1["canonical"]["sha256"] == canon().sha256
        assert s2["tile_partitions"] == ["cowc_dev_feedback"] and set(s2["tile_source_mosaics"]) == set(DEV)
        assert ag2.status[(tid, 0)]["decision"] == "keep_original"
        assert all(r["canonical_sha256"] == canon().sha256 and r["partition"] == "cowc_dev_feedback" for r in ag2.log.records)
    finally:
        h2.shutdown(); h2.server_close()
    # a validly hash-chained record for a held-out tile appended to the log -> restart refuses (fail closed)
    log = FeedbackLog(ag2.log.path)
    body = {k: v for k, v in log.records[0].items() if k not in ("seq", "prev_hash", "hash", "supersedes")}
    log.append(dict(body, tile_id=f"cowc15__{LEFT4}_patch_0_0", tile_name=f"{LEFT4}_patch_0_0", source_image=LEFT4))
    with pytest.raises(P.PartitionError):
        AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / "wd", use_sam=False, tiles=dev_tiles(tmp_path, DEV))
    # a record logged under a different canonical manifest version -> refused
    w2 = tmp_path / "wd2"; a = AgentV3("cowc_feedback_pool", "R1", workdir=w2, use_sam=False, tiles=dev_tiles(tmp_path, DEV))
    t0 = sorted(a.tiles)[0]
    body = {k: v for k, v in a._base_rec(t0, "tile", "complete_tile", {}).items()}
    a.log.append(dict(body, canonical_sha256="0" * 64))
    with pytest.raises(P.PartitionError):
        AgentV3("cowc_feedback_pool", "R1", workdir=w2, use_sam=False, tiles=dev_tiles(tmp_path, DEV))
    # restarting with the REAL canonical allocation loads exactly the frozen bucket, every time
    for _ in range(2):
        r = AgentV3("cowc_reference_within_domain", "R1", workdir=tmp_path / "wd3", use_sam=False)
        assert sorted(t["name"] for t in r.tiles.values()) == sorted(canon().buckets["cowc_reference_within_domain"]["tiles"])
        assert {t["source_image"] for t in r.tiles.values()} == set(WITHIN) and r.blinded


# ---------------------------------------------------------------------------------------------- 5
def test_5_every_exported_dataset_respects_the_canonical_manifest(tmp_path):
    import partitions as P
    from experiments.v3.export_detector_lists import build_lists
    c = canon()
    train = [f"A:/COWC_512_VS/train/images/{m}_patch_0_0.png" for m in DEV] + [f"{DEV[2]}_patch_512_0_gsd60cm.png"]
    val = ["A:/COWC_Points_512/val/images/Vaihingen_ISPRS_TOP_Mosaic_09cm_scaled_15cm_Gray_patch_0_0.png"]
    pilot = c.buckets["pilot_usability"]["tiles"][0]
    ex = build_lists(train + [pilot + ".png"], val, "cowc_original_lr")
    assert ex["train_partitions"] == ["cowc_dev_feedback"] and ex["val_partitions"] == ["cowc_detector_dev_val"]
    assert ex["excluded_pilot_tiles"] == [pilot + ".png"] and ex["canonical_sha256"] == c.sha256
    for m in WITHIN + utah():                     # evaluation imagery (and its degraded derivatives) never trains a detector
        for name in (f"{m}_patch_0_0.png", f"{m}_patch_0_0_gsd30cm.png", f"degraded/60cm/{m}_patch_512_512.png"):
            with pytest.raises(P.PartitionViolation):
                build_lists([name], val, "x")
    with pytest.raises(P.PartitionViolation):
        build_lists([val[0]], [], "x")           # Vaihingen is validation only
    with pytest.raises(P.PartitionViolation):
        build_lists(train, [train[0]], "x")      # dev imagery is not detector validation
    with pytest.raises(P.PartitionError):
        build_lists([f"{DEV[0]}_and_{WITHIN[0]}_mix.png"], [], "x")   # conflicting sources fail closed
    # every frozen campaign bucket only contains tiles of its allowed partitions
    for b, d in c.buckets.items():
        assert {c.partition_of(n) for n in d["tiles"]} <= set(d["allowed_partitions"])


# ---------------------------------------------------------------------------------------------- 6
def test_6_existing_feedback_reconstructed_without_reannotation(tmp_path):
    import partitions as P
    import experiments.v3.eval_human_rounds as E
    from agent.core_v3 import AgentV3
    wd = tmp_path / "wd"
    dev = AgentV3("cowc_feedback_pool", "R1", workdir=wd, use_sam=False, tiles=dev_tiles(tmp_path))
    for tid in sorted(dev.tiles):
        for i, o in enumerate(dev.tiles[tid]["objects"]):
            if o["point_source"] == "cowc_dot":
                if i % 2:
                    dev.decide(tid, i, "manual_correction", obb=o["_truth"], timing={"active_ms": 5000, "t_decide_ms": 1500, "t_edit_ms": 3500})
                else:
                    dev.decide(tid, i, "approve_candidate", timing={"active_ms": 1500, "t_decide_ms": 1500})
    ref = AgentV3("cowc_reference_utah", "R1", workdir=wd, use_sam=False,
                  tiles=synth_tiles(tmp_path, [(f"cowc15__{utah()[2]}_patch_0_0", "Utah_AGRC", utah()[2], None, 3)]))
    rt = sorted(ref.tiles)[0]
    for i in ref.visible_objects(rt):
        ref.decide(rt, i, "reference_obb", obb=ref.tiles[rt]["objects"][i]["_truth"], timing={"active_ms": 4000})
    ref.add_missing(rt, [210, 30, 30, 12, 0.1], timing={"active_ms": 2000}); ref.complete_tile(rt)
    logdir = wd / "logs/v3"
    recs = E.load_dev(logdir)                            # replay for training / every ablation, no new annotation
    assert len(recs) == sum(1 for r in dev.log.records if r["kind"] == "object") and all(r["trainable"] for r in recs)
    refs = E.load_reference(logdir, "cowc_reference_utah")
    assert refs[rt]["complete"] and len(refs[rt]["added"]) == 1 and refs[rt]["partition"] == "cowc_eval_cross_domain"
    dev2 = AgentV3("cowc_feedback_pool", "R1", workdir=wd, use_sam=False, tiles=dev_tiles(tmp_path))
    for tid in dev.tiles:
        assert dev2.final_labels(tid) == dev.final_labels(tid)
    ref2 = AgentV3("cowc_reference_utah", "R1", workdir=wd, use_sam=False,
                   tiles=synth_tiles(tmp_path, [(f"cowc15__{utah()[2]}_patch_0_0", "Utah_AGRC", utah()[2], None, 3)]))
    assert ref2.final_labels(rt) == ref.final_labels(rt) and rt in ref2.complete
    # quarantined records are preserved byte-exact, listed with hashes, and skipped (never replayed / trained)
    q = json.loads((ROOT / "quarantine/QUARANTINE_MANIFEST.json").read_text())
    assert hashlib.sha256((ROOT / "quarantine/QUARANTINE_MANIFEST.json").read_bytes()).hexdigest() == (ROOT / "quarantine/QUARANTINE_MANIFEST.sha256").read_text().split()[0]
    c = canon()
    for e in q["entries"]:
        f = ROOT / e["file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == e["sha256"]
        rs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        assert len(rs) == e["n_records"] and all(c.is_quarantined(r) for r in rs)
    qlog = tmp_path / "qlogs"
    (qlog / "cowc_feedback_pool").mkdir(parents=True)
    shutil.copy(ROOT / q["entries"][0]["file"], qlog / "cowc_feedback_pool" / "R1__p1.jsonl")
    assert E.load_dev(qlog) == []                       # contaminated LEFT 0004 smoke records: skipped, not trained


# ---------------------------------------------------------------------------------------------- 7
def test_7_live_gui_uses_the_evaluated_neural_ranker(tmp_path):
    import partitions as P
    from gui.server_v3 import serve_v3
    from agent.core_v3 import AgentV3, load_freeze
    from agent.policy.neural_ranker_v3 import NeuralRankerV3, AUTO_ACCEPT_ENABLED
    fz = load_freeze()["initial_policy"]["artifacts"]
    p = port(); h, ag, tok = serve_v3(p, "cowc_feedback_pool", "R1", use_sam=False, workdir=tmp_path / "wd", block=False, prefetch=False)
    try:
        s = get(p, "/api/v3/session", tok)
        assert type(ag.neural) is NeuralRankerV3 and ag.neural.has_quality_head is False and AUTO_ACCEPT_ENABLED is False
        assert s["policy"]["neural_class"] == "NeuralRankerV3" and s["policy"]["neural_has_quality_head"] is False and s["policy"]["auto_accept"] is False
        assert s["policy"]["neural_sha256"] == fz["v3_init_neural.pt"] == hashlib.sha256((ROOT / "agent/policy/v3/v3_init_neural.pt").read_bytes()).hexdigest()
        assert s["canonical"]["sha256"] == P.CANONICAL_SHA256 and s["data_source"] == "canonical_allocation"
        t = get(p, "/api/v3/tiles", tok)["tiles"]
        assert len(t) == 77 and s["excluded_protocol_arm_tiles"] == 18 and {r["source_image"] for r in t} == set(DEV) and {r["partition"] for r in t} == {"cowc_dev_feedback"}
    finally:
        h.shutdown(); h.server_close()
    # a swapped / tampered active policy fails closed
    pol = tmp_path / "wd" / "agent/policy/v3_versions"; pol.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "agent/policy/v3/v3_init_neural.pt", pol / "v3_r1_neural.pt"); shutil.copy(ROOT / "agent/policy/v3/v3_init_logistic.json", pol / "v3_r1_logistic.json")
    (pol / "v3_r1_meta.json").write_text(json.dumps({"sha256": {"neural": "0" * 64, "logistic": "0" * 64}}))
    (pol / "ACTIVE.json").write_text(json.dumps({"neural": "v3_r1_neural.pt", "logistic": "v3_r1_logistic.json", "version": "v3_r1"}))
    with pytest.raises(P.PartitionError):
        AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / "wd", use_sam=False)


# ---------------------------------------------------------------------------------------------- freeze amendment
def test_v3_1_freeze_amendment_matches_code_and_keeps_v3_freeze():
    p = ROOT / "manifests/reclaim_v3_1_freeze.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == (ROOT / "manifests/reclaim_v3_1_freeze.sha256").read_text().split()[0]
    A = json.loads(p.read_text())
    v3 = ROOT / "manifests/reclaim_v3_freeze.json"
    assert A["amends"]["sha256"] == hashlib.sha256(v3.read_bytes()).hexdigest() == (ROOT / "manifests/reclaim_v3_freeze.sha256").read_text().split()[0]
    assert A["canonical_partition_manifest"]["sha256"] == canon().sha256
    p32 = ROOT / "manifests/reclaim_v3_2_freeze.json"
    if p32.exists():
        A32 = json.loads(p32.read_text())
        assert hashlib.sha256(p32.read_bytes()).hexdigest() == (ROOT / "manifests/reclaim_v3_2_freeze.sha256").read_text().split()[0]
        assert A32["amends"]["v3_1_freeze"]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        # partitions.py and canonical_partitions.json must remain byte-identical to v3.1
        assert hashlib.sha256((ROOT / "partitions.py").read_bytes()).hexdigest() == A["code_sha256"]["partitions.py"]
        for f, h in A32["code_sha256"].items():
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    else:
        for f, h in A["code_sha256"].items():
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    assert A["dataset_partitions"]["cowc_eval_within_domain"]["source_mosaics"] == WITHIN
    assert A["bucket_partitions"]["cowc_feedback_pool"]["allowed_partitions"] == ["cowc_dev_feedback"]
