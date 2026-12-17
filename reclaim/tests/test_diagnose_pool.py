import json, socket, urllib.request, urllib.error
import pytest
import agent.tools.segmentation as seg
from agent.core import Agent
from gui.server import serve

@pytest.fixture
def no_sam(monkeypatch):
    calls = {"n": 0}
    def boom(self, *a, **k):
        calls["n"] += 1
        raise AssertionError("SAM backend constructed")
    monkeypatch.setattr(seg.SamBackend, "__init__", boom)
    orig_set = seg.SamBackend.set
    def spy_set(self, *a, **k):
        calls["enc"] = calls.get("enc", 0) + 1
        return orig_set(self, *a, **k)
    monkeypatch.setattr(seg.SamBackend, "set", spy_set)
    return calls

def test_diagnose_pool_zero_sam_and_lazy_repair_preserved(tmp_path, no_sam):
    ag = Agent(use_sam=True, workdir=tmp_path)
    t = sorted(ag.tiles)[0]
    ag.feedback  # keep reference
    s = ag.diagnose_pool()
    assert no_sam["n"] == 0 and s["sam_calls"] == 0 and ag._sam is None
    assert s["tiles_diagnosed"] == 25 and s["objects_diagnosed"] == 403
    objs = ag.state["objects"]
    assert len(objs) == 403
    for o in objs.values():
        assert o["candidate"] is None                       # repair stays lazy
        assert "suspected_failure" in o and "flagged" in o and "p_best_repair" in o
    assert ag.oid(t, 0) in objs
    # persisted
    saved = json.loads((tmp_path / "gui/session/state.json").read_text())
    assert saved["diagnosed_pool"]["objects"] == 403
    # lazy repair still happens when a vehicle is opened
    with pytest.raises(AssertionError, match="SAM backend constructed"):
        ag._ensure(t, 0)                       # opening a vehicle is what triggers SAM (lazy)
    assert no_sam["n"] == 1

def test_diagnose_pool_does_not_overwrite_verified_or_candidates(tmp_path):
    ag = Agent(use_sam=False, workdir=tmp_path)
    t = sorted(ag.tiles)[0]
    ag.feedback(t, 0, "keep_original")
    before = dict(ag.state["objects"][ag.oid(t, 0)])
    ag.diagnose_pool()
    after = ag.state["objects"][ag.oid(t, 0)]
    assert after["status"] == "verified_original" == before["status"]
    assert after["candidate"] == before["candidate"] and after["tried"] == before["tried"]
    assert after["final_obb"] == before["final_obb"]

def test_priority_vs_alpha_and_only_flagged(tmp_path):
    ag = Agent(use_sam=False, workdir=tmp_path)
    ag.diagnose_pool()
    alpha = ag.list_samples()
    assert [(r["tile_id"], r["obj"]) for r in alpha] == sorted((r["tile_id"], r["obj"]) for r in alpha)
    assert len(alpha) == 403 and {"tile_id", "obj", "status"} <= set(alpha[0])
    pr, tiles = ag.samples_and_tiles("priority")
    scores = [t["tile_priority_score"] for t in tiles]
    assert scores == sorted(scores, reverse=True)
    assert pr[0]["tile_id"] == tiles[0]["tile_id"]
    # vehicles within a tile are ordered by priority score
    first = [r["priority_score"] for r in pr if r["tile_id"] == tiles[0]["tile_id"]]
    assert first == sorted(first, reverse=True)
    # each tile appears as one contiguous block
    seen, prev = set(), None
    for r in pr:
        if r["tile_id"] != prev:
            assert r["tile_id"] not in seen; seen.add(r["tile_id"]); prev = r["tile_id"]
    fl = ag.list_samples(sort="priority", only_flagged=True)
    assert fl and all(r["flagged"] for r in fl) and len(fl) == sum(r["flagged"] for r in alpha)
    with pytest.raises(AssertionError):
        ag.list_samples(sort="bogus")

def _port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def _call(port, path, token, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Reclaim-Token": token or "", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())

def test_api_diagnose_pool_and_samples_params(tmp_path):
    port = _port()
    httpd, agent, token = serve(port=port, use_sam=False, token="tok", workdir=tmp_path, block=False)
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            _call(port, "/api/diagnose_pool", None, {})
        assert e.value.code == 401
        base = _call(port, "/api/samples", token)
        assert len(base["samples"]) == 403 and len(base["tiles"]) == 25 and base["sort"] == "alpha"
        d = _call(port, "/api/diagnose_pool", token, {})
        assert d["objects_diagnosed"] == 403 and d["tiles_diagnosed"] == 25
        st = _call(port, "/api/state", token)
        assert st["diagnosed_pool"]["objects"] == 403 and st["startup_diagnose_pool"] is False
        r = _call(port, "/api/samples?sort=priority&only_flagged=1", token)
        assert r["samples"] and all(x["flagged"] for x in r["samples"])
        sc = [t["tile_priority_score"] for t in r["tiles"]]
        assert sc == sorted(sc, reverse=True)
        with pytest.raises(urllib.error.HTTPError) as e:
            _call(port, "/api/samples?sort=weird", token)
        assert e.value.code == 400
    finally:
        httpd.shutdown()

def test_startup_diagnose_pool_flag(tmp_path):
    port = _port()
    httpd, agent, token = serve(port=port, use_sam=False, token="tok", workdir=tmp_path, block=False, diagnose_pool=True)
    try:
        st = _call(port, "/api/state", token)
        assert st["startup_diagnose_pool"] is True and st["diagnosed_pool"]["objects"] == 403
    finally:
        httpd.shutdown()
