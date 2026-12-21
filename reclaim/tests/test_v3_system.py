"""RECLAIM v3 tests: simplified ranker (no quality head, no auto-accept), tile-completion default + no cost leakage,
blinded reference mode + policy-leak guards, missing / duplicate vehicles + complete-image metrics, COWC dot
preservation, immutable replayable log, eval harness smoke test, v3 GUI API, freeze manifest."""
import hashlib, json, math, socket, urllib.request, urllib.error
from pathlib import Path
import cv2, numpy as np, pytest
from evaluation.metrics import obb_corners, poly_iou

ROOT = Path(__file__).resolve().parents[1]


def synth_tiles(tmp, specs):
    """specs: list of (tile_id, city, source_image, partition, n_cars). Draws grey cars on a dark background."""
    tiles = {}
    for tid, city, src, part, n in specs:
        img = np.full((256, 256, 3), 50, np.uint8); objs = []
        for k in range(n):
            o = [40 + 45 * (k % 4), 50 + 60 * (k // 4), 30, 12, 0.3 * k]
            cv2.fillPoly(img, [np.round(obb_corners(o)).astype(np.int32)], (190, 190, 190))
            dot = [o[0] + 2.0, o[1] - 1.5]
            objs.append({"point": dot, "point_source": "cowc_dot", "original_obb": [o[0] + 3, o[1] - 2, 36, 16, 0.3 * k + 0.2],
                         "baseline_source": "lr_matched", "_truth": o})
        objs.append({"point": [230.0, 230.0], "point_source": "lr_obb_center", "original_obb": [230.0, 230.0, 30.0, 12.0, 0.0], "baseline_source": "lr_unmatched_obb"})
        p = tmp / f"{tid}.png"; cv2.imwrite(str(p), img)
        tiles[tid] = {"tile_id": tid, "name": tid, "ds": "cowc15", "img": str(p), "w": 256, "h": 256, "city": city, "source_image": src,
                      "partition": part, "density_bin": "sparse(<10)", "objects": objs, "reference": None}
    return tiles


def dev_agent(tmp, round_id="R1", tiles=None):
    from agent.core_v3 import AgentV3
    tiles = tiles or synth_tiles(tmp, [("cowc15__Toronto_ISPRS_03553_patch_0_0", "Toronto_ISPRS", "Toronto_ISPRS_03553", "cowc_dev_feedback", 5),
                                       ("cowc15__Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001_patch_0_512", "Selwyn_LINZ", "Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001", "cowc_dev_feedback", 4)])
    return AgentV3("cowc_feedback_pool", round_id, workdir=tmp / "wd", use_sam=False, tiles=tiles)


def ref_agent(tmp, bucket="cowc_reference_utah", tiles=None):
    from agent.core_v3 import AgentV3
    tiles = tiles or synth_tiles(tmp, [("cowc15__Utah_AGRC_12TVL180140_patch_0_0", "Utah_AGRC", "Utah_AGRC_12TVL180140", "cowc_eval_cross_domain", 4),
                                       ("cowc15__Utah_AGRC_12TVL200180_patch_512_0", "Utah_AGRC", "Utah_AGRC_12TVL200180", "cowc_eval_cross_domain", 3)])
    return AgentV3(bucket, "R1", workdir=tmp / "wd", use_sam=False, tiles=tiles)


# ------------------------------------------------------------------ ranker
def test_neural_ranker_v3_has_no_quality_head_and_no_auto_accept(tmp_path):
    from agent.policy import neural_ranker_v3 as M
    assert M.AUTO_ACCEPT_ENABLED is False
    rng = np.random.default_rng(0); N, K, d = 60, 6, 5
    Fs = rng.normal(size=(N, K, d)).astype(np.float32); Ys = 1 / (1 + np.exp(-3 * Fs[:, :, 0]))
    m = M.NeuralRankerV3(seed=0, epochs=150).fit(Fs, Ys)
    assert m.has_quality_head is False and not hasattr(m.net, "iou") and not hasattr(m.net, "succ")
    assert len(list(m.net.children())[-1].parameters().__next__().shape) == 2 and m.net.score.out_features == 1
    acc = np.mean([np.argmax(m.scores(Fs[i])) == np.argmax(Ys[i]) for i in range(N)]); assert acc > 0.6
    p = tmp_path / "x.pt"; m.save(p); m2 = M.NeuralRankerV3.load(p); assert np.allclose(m.scores(Fs[0]), m2.scores(Fs[0]))
    with pytest.raises(FileExistsError):
        m.save(p)
    mp = M.NeuralRankerV3(seed=0, epochs=50).fit(Fs[:10], Ys[:10], partial=[(Fs[11], 0, True), (Fs[12], 1, False)]); assert mp.n_partial == 2


def test_v3_init_policy_artifacts_and_feature_exclusions():
    from agent.policy.neural_ranker_v3 import NeuralRankerV3, FeatureMatchedLogistic, V3_EXCLUDED_DIAG
    meta = json.loads((ROOT / "agent/policy/v3/v3_init_meta.json").read_text())
    for f, h in meta["sha256"].items():
        assert hashlib.sha256((ROOT / "agent/policy/v3" / f).read_bytes()).hexdigest() == h
    assert "center_to_point" in V3_EXCLUDED_DIAG and meta["excluded_features"]["diagnostics"] == list(V3_EXCLUDED_DIAG)
    nn = NeuralRankerV3.load(ROOT / "agent/policy/v3/v3_init_neural.pt"); assert nn.version == "v3_init" and not nn.has_quality_head


# ------------------------------------------------------------------ acquisition
def test_tile_completion_is_default_everywhere():
    from agent.verification import acquisition_v3 as A
    from agent.core import Agent
    import inspect
    assert A.DEFAULT_STRATEGY == "tile_completion"
    assert inspect.signature(Agent.tiles_ranked).parameters["order"].default == "tile_completion"
    assert Agent.TILE_ORDERS[0] == "tile_completion"
    for s in ("recovery_deficit", "union_bound", "uncertainty", "random", "alpha"):
        assert s in A.STRATEGIES
    assert 'value="tile_completion" selected' in (ROOT / "gui/static/tile.html").read_text()
    assert 'value="tile_completion" selected' in (ROOT / "gui/static/v3.html").read_text()


def test_no_cost_leakage_in_acquisition():
    from agent.verification import acquisition_v3 as A
    recs = [{"id": f"t{j}#{i}", "image": f"t{j}", "obj": i, "f": 0.1 + 0.08 * ((i * 7 + j) % 10), "p_best": 0.6, "verified": False} for j in range(4) for i in range(5)]
    with pytest.raises(A.CostLeakError):
        A.public_view([dict(recs[0], true_cost=4.0)] + recs[1:])
    with pytest.raises(A.CostLeakError):
        A.scores([dict(r, correct0=True) for r in recs])
    for strat in ("tile_completion", "recovery_deficit", "union_bound", "uncertainty", "alpha"):
        orders = []
        for perm in range(3):        # different hidden true costs must not change WHICH queries are selected (in order)
            rng = np.random.default_rng(perm); cost = {r["id"]: float(rng.choice([1.0, 4.0, 9.0])) for r in recs}
            priv = [dict(r, true_cost=cost[r["id"]], correct0=bool(rng.random() < .5)) for r in recs]
            revealed = []
            def reveal(i):
                revealed.append(i); return cost[i]
            q, tot, over = A.simulate_revealed(priv, strat, reveal)
            assert revealed == [x for x, _ in q] and len(q) == len(recs)
            orders.append([x for x, _ in q])
        assert orders[0] == orders[1] == orders[2], strat
    q, tot, over = A.simulate_revealed(recs, "tile_completion", lambda i: 4.0, budget=10)
    assert tot == 12 and over == 2       # budget overshoot reported, not hidden


def test_v1_v2_scripts_and_results_preserved_verbatim():
    import subprocess
    files = ["experiments/v2/acq_eval_v2.py", "experiments/simulate_feedback.py", "agent/verification/acquisition.py",
             "agent/verification/acquisition_v2.py", "agent/policy/neural_ranker.py", "experiments/results_v2/ranking_v2.json",
             "experiments/results_v2/acquisition_v2.json", "experiments/v2/prereg_reclaim_v2.json"]
    r = subprocess.run(["git", "diff", "--quiet", "231c28c5" if False else "HEAD", "--"] + files, cwd=ROOT)
    assert r.returncode == 0, "v1/v2 artifacts must not be modified"


# ------------------------------------------------------------------ blinded reference + policy guards
def test_blinded_reference_hides_agent_information_and_never_trains(tmp_path):
    from agent.core_v3 import BlindedViolation, PolicyLeakError, assert_trainable, fit_and_save_policy, AgentV3
    b = ref_agent(tmp_path)
    assert b.blinded and b.session_mode == "blinded_reference"
    tid = sorted(b.tiles)[0]; tv = b.tile_view(tid)
    for o in tv["objects"]:
        assert set(o) == {"obj", "point", "point_source", "decision", "final_obb"}      # no LR box, no candidate, no f
        assert o["point_source"] != "lr_obb_center"
    assert tv["policy"] is None
    with pytest.raises(BlindedViolation):
        b.candidates(tid, 0)
    with pytest.raises(ValueError):
        b.decide(tid, 0, "approve_candidate")
    r = b.decide(tid, 0, "reference_obb", obb=[40, 50, 30, 12, 0.0], timing={"active_ms": 5000})
    assert r["trainable"] is False
    rec = b.log.records[-1]
    with pytest.raises(PolicyLeakError):
        assert_trainable(rec)
    with pytest.raises(PolicyLeakError):
        fit_and_save_policy([rec], tmp_path / "pol")
    with pytest.raises(PolicyLeakError):
        b.policy_update()
    with pytest.raises(BlindedViolation):
        AgentV3("cowc_reference_utah", "R1", workdir=tmp_path / "wd", use_sam=False, tiles=b.tiles, session_mode="dev_feedback")
    # v3.1: Utah data can no longer even be OPENED in a dev bucket (canonical per-mosaic partition, fail closed)
    from partitions import PartitionViolation
    (tmp_path / "u2").mkdir()
    with pytest.raises(PartitionViolation):
        dev_agent(tmp_path, "RX", tiles=ref_agent(tmp_path / "u2").tiles)


def test_dev_feedback_records_full_candidate_vectors_and_timing(tmp_path):
    from agent.core_v3 import ACTION_LIST
    from agent.learning import supervision_v3 as SUP
    a = dev_agent(tmp_path); tid = sorted(a.tiles)[0]
    c = a.candidates(tid, 0)
    assert c["auto_accept"] is False and len(c["actions"]) == 12 and len(c["scores_neural"]) == 12 and len(c["probs_logistic"]) == 12
    assert c["proposed_action"] == ACTION_LIST[int(np.argmax(c["scores_neural"]))] and c["policy"]["neural"] == "v3_init"
    a.decide(tid, 0, "approve_candidate", timing={"active_ms": 2000, "t_decide_ms": 2000, "t_edit_ms": 0})
    a.decide(tid, 1, "manual_correction", obb=a.tiles[tid]["objects"][1]["_truth"], timing={"active_ms": 9000, "t_decide_ms": 2500, "t_edit_ms": 6500})
    a.decide(tid, 2, "keep_original", timing={"active_ms": 1500, "t_decide_ms": 1500})
    recs = [r for r in a.log.records if r["kind"] == "object"]
    assert all(r["trainable"] and r["candidates"]["diag"] and len(r["candidates"]["obbs"]) == 12 for r in recs)
    fv = SUP.full_vector(recs[1]); assert len(fv) == 12 and max(fv) <= 1
    assert SUP.cost_ms(recs[1], "full") == 9000 and SUP.cost_ms(recs[1], "partial") == 2500
    assert len(SUP.partial_labels(recs[2])) in (1, 2)
    meta = a.policy_update("test"); assert meta["version"] == "v3_r1" and meta["n_cowc_records"] == 3 and a.neural.version == "v3_r1"


# ------------------------------------------------------------------ missing / duplicate / complete image
def test_missing_duplicate_and_complete_image_metrics(tmp_path):
    from evaluation.complete_image import complete_image_metrics
    a = dev_agent(tmp_path); tid = sorted(a.tiles)[0]; n0 = len(a.tiles[tid]["objects"])
    a.decide(tid, n0 - 1, "mark_duplicate", timing={"active_ms": 800})
    r = a.add_missing(tid, [200, 40, 30, 12, 0.0], timing={"active_ms": 4000})
    assert r["obj"] == n0 and a.tiles[tid]["objects"][n0]["point_source"] == "human_added"
    rec = [x for x in a.log.records if x["decision"] == "add_missing"][0]; assert rec["tag"] == "missing_vehicle_added"
    labels = a.final_labels(tid)
    assert [200.0, 40.0, 30.0, 12.0, 0.0] in [list(map(float, l)) for l in labels]
    assert a.tiles[tid]["objects"][n0 - 1]["original_obb"] not in labels           # duplicate excluded from export
    with pytest.raises(ValueError):
        a.complete_tile(tid)                                                         # undecided vehicles remain
    refs = [[10, 10, 30, 12, 0], [100, 100, 30, 12, 0], [200, 200, 30, 12, 0]]
    preds = [[10, 10, 30, 12, 0], [11, 10, 30, 12, 0], [100, 101, 30, 12, 0]]
    m = complete_image_metrics(preds, refs)
    assert m["tp"] == 2 and m["fn_missing"] == 1 and m["fp"] == 1 and m["duplicates"] == 1
    assert abs(m["precision"] - 2 / 3) < 1e-9 and abs(m["recall"] - 2 / 3) < 1e-9 and m["matched_mean_iou"] > 0.8


# ------------------------------------------------------------------ COWC dots
def test_cowc_dots_preserved_and_distinguished(tmp_path):
    from staging.stage_cowc_v3 import tile_objects, PLACEHOLDER_PX
    dots = [[10.25, 20.5], [100.0, 100.0], [300.0, 300.0]]
    obbs = [[12.0, 21.0, 30, 12, 0.1], [101.0, 99.0, 30, 12, 0.0], [450.0, 450.0, 30, 12, 0.0]]
    objs, nm, nud, nuo = tile_objects(dots, obbs)
    assert nm == 2 and nud == 1 and nuo == 1
    cowc = [o for o in objs if o["point_source"] == "cowc_dot"]
    assert [o["point"] for o in cowc] == dots                                      # verbatim, never replaced by box centres
    assert cowc[2]["baseline_source"] == "lr_dropped_placeholder" and cowc[2]["original_obb"][2] == PLACEHOLDER_PX
    assert [o for o in objs if o["point_source"] == "lr_obb_center"][0]["original_obb"] == obbs[2]
    a = dev_agent(tmp_path); tid = sorted(a.tiles)[0]
    a.decide(tid, 0, "keep_original", timing={"active_ms": 1})
    r = a.log.records[-1]; assert r["point_source"] == "cowc_dot" and r["point"] == a.tiles[tid]["objects"][0]["point"]
    man = ROOT / "manifests/cowc_v3_staged_manifest.json"
    if man.exists():
        M = json.loads(man.read_text())
        assert set(M["point_source_schema"]) == {"cowc_dot", "lr_obb_center", "eagle_box_center"}
        assert all(t["city"] in ("Toronto_ISPRS", "Selwyn_LINZ", "Utah_AGRC") for t in M["tiles"])
        assert not any(m in json.dumps(M["allocation"]).lower() for m in ("potsdam", "columbus", "vaihingen"))
        used = [n for b, v in M["allocation"].items() if b != "iaa_repeat" for n in v]; assert len(used) == len(set(used))


# ------------------------------------------------------------------ log immutability + replay
def test_log_is_hash_chained_and_state_replays(tmp_path):
    from agent.core_v3 import AgentV3
    a = dev_agent(tmp_path); tid = sorted(a.tiles)[0]
    a.decide(tid, 0, "keep_original", timing={"active_ms": 1}); a.decide(tid, 0, "quarantine", timing={"active_ms": 1})
    a.add_missing(tid, [200, 40, 30, 12, 0.0], timing={"active_ms": 1})
    b = AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / "wd", use_sam=False, tiles=synth_tiles(tmp_path, [(tid, a.tiles[tid]["city"], a.tiles[tid]["source_image"], "cowc_dev_feedback", 5)]))
    assert b.status[(tid, 0)]["decision"] == "quarantine" and b.status[(tid, 0)]["supersedes"] == 0
    assert any(o["point_source"] == "human_added" for o in b.tiles[tid]["objects"])
    p = a.log.path; lines = p.read_text().splitlines(); lines[0] = lines[0].replace("keep_original", "approve_candidate"); p.write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError):
        AgentV3("cowc_feedback_pool", "R1", workdir=tmp_path / "wd", use_sam=False, tiles=b.tiles)


# ------------------------------------------------------------------ eval harness smoke test (synthetic logs)
def test_eval_human_rounds_smoke(tmp_path):
    import experiments.v3.eval_human_rounds as E
    a = dev_agent(tmp_path)
    for tid in sorted(a.tiles):
        for i, o in enumerate(a.tiles[tid]["objects"]):
            if o["point_source"] != "cowc_dot":
                continue
            if i % 2:
                a.decide(tid, i, "manual_correction", obb=o["_truth"], timing={"active_ms": 9000 + i, "t_decide_ms": 2000, "t_edit_ms": 7000 + i})
            else:
                a.decide(tid, i, "approve_candidate", timing={"active_ms": 2000, "t_decide_ms": 2000})
    b = ref_agent(tmp_path)
    for tid in sorted(b.tiles):
        for i in b.visible_objects(tid):
            b.decide(tid, i, "reference_obb", obb=b.tiles[tid]["objects"][i]["_truth"], timing={"active_ms": 6000})
        b.add_missing(tid, [220, 30, 30, 12, 0.0], timing={"active_ms": 3000}); b.complete_tile(tid, {"active_ms": 0})
    logdir = tmp_path / "wd/logs/v3"
    dev = E.load_dev(logdir); refs = E.load_reference(logdir, "cowc_reference_utah")
    assert len(dev) == 9 and all(m["complete"] for m in refs.values())
    from agent.core_v3 import ACTION_LIST
    evc = {}
    for tid, m in refs.items():
        for obj, ref in m["objects"].items():
            o, x, s = b._object_features(tid, obj, ACTION_LIST)
            evc[(tid, obj)] = {"actions": ACTION_LIST, "obbs": [o[k]["obb"] for k in ACTION_LIST], "diag": [o[k]["diag"] for k in ACTION_LIST], "x": x, "suspected_failure": s}
        m["lr_unmatched"] = [[230.0, 230.0, 30.0, 12.0, 0.0]]
    E.attach_q(evc, refs)
    res = E.run(dev, evc, refs, quick=True)
    regimes = {c["regime"] for c in res["learning_curves_matched_time"]}; assert regimes == {"full", "partial"}
    assert all("neural" in c and "logistic" in c for c in res["learning_curves_matched_time"])
    full0 = [c for c in res["learning_curves_matched_time"] if c["budget_s"] == 60 and c["order_seed"] is None]
    assert {c["regime"]: c["spent_s"] <= 60 for c in full0} == {"full": True, "partial": True}
    p60 = {c["regime"]: c["n_records"] for c in full0}; assert p60["partial"] >= p60["full"]          # binary is cheaper per record
    st = res["full_supervision_by_stratum"]
    assert set(st["by_source_image"]) == {"Utah_AGRC_12TVL180140", "Utah_AGRC_12TVL200180"} and set(st["by_city"]) == {"Utah_AGRC"} and st["by_imaging_condition"]
    ci = st["complete_image_pooled"]; assert ci["fn_missing"] >= 2 and ci["fp"] >= 2           # missing + extra boxes counted
    assert "ci95_source_image_bootstrap" in st["pooled"]
    cva = res["corrections_vs_approvals"]; assert cva["corrections_only"]["n"] == 4 and cva["approvals_keeps_only"]["n"] == 5 and "matched_time" in cva
    assert set(res["ablations"]) >= {"full_reclaim", "a_no_feedback_updates", "b_no_full_vector_supervision", "c_no_candidate_diagnostics",
                                     "d_logistic_instead_of_neural", "e_no_prioritized_query_selection", "f_no_adaptive_repair_selection"}
    assert set(res["ablations"]["e_no_prioritized_query_selection"]) == {"tile_completion", "recovery_deficit", "union_bound", "uncertainty", "random", "alpha"}
    assert {e["corrections_budget"] for e in res["feedback_efficiency_corrections"]} == {0, 1, None}


# ------------------------------------------------------------------ v3 GUI API
def _port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def _call(port, path, tok, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Reclaim-Token": tok, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read(); return json.loads(b) if r.headers["Content-Type"].startswith("application/json") else b

def test_v3_gui_api_dev_and_blinded(tmp_path):
    from gui.server_v3 import serve_v3
    tiles = dev_agent(tmp_path).tiles
    port = _port(); httpd, agent, tok = serve_v3(port, "cowc_feedback_pool", "R1", use_sam=False, workdir=tmp_path / "wd2", block=False, tiles=tiles, prefetch=False)
    try:
        assert b"RECLAIM v3" in _call(port, "/", tok)
        q = _call(port, "/api/v3/tiles", tok); assert q["order"] == "tile_completion"
        tid = q["tiles"][0]["tile_id"]; c = _call(port, f"/api/v3/candidates?tile={tid}&obj=0", tok); assert c["auto_accept"] is False
        r = _call(port, "/api/v3/decide", tok, {"tile": tid, "obj": 0, "decision": "approve_candidate", "timing": {"active_ms": 1500, "t_decide_ms": 1500}})
        assert r["trainable"] is True
        r = _call(port, "/api/v3/add_missing", tok, {"tile": tid, "obb": [200, 40, 30, 12, 0], "timing": {"active_ms": 900}}); assert r["obj"] >= 5
        with pytest.raises(urllib.error.HTTPError) as e:
            _call(port, "/api/v3/tiles", "bad")
        assert e.value.code == 401
    finally:
        httpd.shutdown()
    port = _port(); httpd, agent, tok = serve_v3(port, "cowc_reference_utah", "R1", use_sam=False, workdir=tmp_path / "wd3", block=False,
                                                 tiles=ref_agent(tmp_path).tiles, prefetch=False)
    try:
        s = _call(port, "/api/v3/session", tok); assert s["blinded"] and s["policy"] is None
        tid = _call(port, "/api/v3/tiles?order=tile_completion", tok)["tiles"][0]["tile_id"]
        with pytest.raises(urllib.error.HTTPError) as e:
            _call(port, f"/api/v3/candidates?tile={tid}&obj=0", tok)
        assert e.value.code == 403
        tv = _call(port, f"/api/v3/tile?tile={tid}", tok); assert "original_obb" not in json.dumps(tv) and "proposed" not in json.dumps(tv)
        with pytest.raises(urllib.error.HTTPError) as e:
            _call(port, "/api/v3/policy/update", tok, {})
        assert e.value.code == 403
    finally:
        httpd.shutdown()


# ------------------------------------------------------------------ freeze manifest
def test_freeze_manifest_is_complete_and_unchanged():
    p = ROOT / "manifests/reclaim_v3_freeze.json"
    h = (ROOT / "manifests/reclaim_v3_freeze.sha256").read_text().split()[0]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    F = json.loads(p.read_text())
    assert F["initial_policy"]["neural"]["auxiliary_quality_head"] is False and F["initial_policy"]["auto_accept"] is False
    assert len(F["repair_procedures"]) == 12
    parts = F["dataset_partitions"]
    assert parts["cowc_dev_feedback"]["cities"] == ["Toronto_ISPRS", "Selwyn_LINZ"] and parts["cowc_eval_fresh"]["cities"] == ["Utah_AGRC"]
    assert "Potsdam_ISPRS" in json.dumps(parts["forbidden"]) and "Columbus_CSUAV_AFRL" in json.dumps(parts["forbidden"])
    assert F["acquisition"]["operational_default"] == "tile_completion"
    for k in ("E0", "E1", "E2", "E3", "E4", "E5"):
        assert k in F["eagle_weak_supervision_benchmark"]["conditions"]
    assert F["feedback_efficiency"]["complete_correction_budgets"][:5] == [0, 25, 50, 100, 200]
    assert sorted(k[0] for k in F["annotation_ablations"] if k[1] == "_") == list("abcdef")
    assert F["detector_training"]["status"].startswith("NOT AUTHORIZED")
