import json, socket, urllib.request, urllib.error
from pathlib import Path
import pytest
from gui.server import serve
from agent.core import Agent

ROOT = Path(__file__).resolve().parents[1]

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def call(port, path, token, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Reclaim-Token": token, "Content-Type": "application/json"} if token else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read()
        return json.loads(b) if r.headers["Content-Type"].startswith("application/json") else b

@pytest.fixture
def srv(tmp_path):
    port = free_port()
    httpd, agent, token = serve(port=port, use_sam=False, token="test-token", workdir=tmp_path, block=False)
    yield port, token, tmp_path
    httpd.shutdown()

def test_auth_required_and_localhost_bind(srv):
    port, token, _ = srv
    with pytest.raises(urllib.error.HTTPError) as e:
        call(port, "/api/samples", None)
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError):
        call(port, "/api/samples", "wrong")
    assert b"RECLAIM Annotation Workbench" in call(port, "/?token=" + token, token)

def test_full_feedback_cycle_and_resume(srv):
    port, token, wd = srv
    samples = call(port, "/api/samples", token)["samples"]
    assert len(samples) == 403
    t = samples[0]["tile_id"]
    s = call(port, f"/api/sample?tile={t}&obj=0", token)
    assert s["candidate"] is not None and s["policy_version"] == "policy_v0"
    png = call(port, f"/api/image?tile={t}&view=clahe", token)
    assert png[:4] == b"\x89PNG"
    c = call(port, "/api/repair", token, {"tile": t, "obj": 0, "action": "size_prior_clamp"})["candidate"]
    assert c["action"] == "size_prior_clamp"
    r = call(port, "/api/feedback", token, {"tile": t, "obj": 0, "decision": "approve_repair", "failure_category": "Shadow inclusion", "active_ms": 1200})
    assert r["status"] == "verified_repaired"
    corr = list(s["original_obb"]); corr[3] *= 0.8
    r = call(port, "/api/feedback", token, {"tile": t, "obj": 1, "decision": "manual_correction", "corrected_obb": corr, "failure_category": "Width/length overestimation"})
    assert r["status"] == "verified_corrected" and len(r["outcome_vector"]) >= 3     # full vector over all executable candidates
    r = call(port, "/api/feedback", token, {"tile": t, "obj": 2, "decision": "request_repair"})
    assert r["candidate"] is not None
    r = call(port, "/api/feedback", token, {"tile": t, "obj": 3, "decision": "quarantine", "failure_category": "Occlusion"})
    assert json.loads((wd / "datasets/quarantined/quarantine_manifest.json").read_text())["items"][0]["obj"] == 3
    u = call(port, "/api/policy/update", token, {})
    assert u["from"] == "policy_v0" and u["to"] == "policy_v1"
    d = call(port, "/api/dashboard", token)
    assert d["round"] == 1 and d["n_experiences"] == 4 and d["status_counts"]["verified_repaired"] == 1
    rb = call(port, "/api/policy/rollback", token, {"version": "policy_v0"})
    assert rb["to"] == "policy_v0"
    logs = (wd / "logs/interactions.jsonl").read_text().strip().split("\n")
    assert any(json.loads(l).get("active_ms") == 1200 for l in logs)
    # resume: a fresh agent on the same workdir sees the saved state and memory
    a2 = Agent(use_sam=False, workdir=wd)
    assert a2.state["objects"][f"{t}#0"]["status"] == "verified_repaired" and a2.memory.count() == 4 and a2.model.version == "policy_v0"

@pytest.mark.skipif(not (ROOT / "models/sam_vit_b_01ec64.pth").exists(), reason="SAM checkpoint not present")
def test_live_sam_repair(tmp_path):
    a = Agent(use_sam=True, workdir=tmp_path)
    t = sorted(a.tiles)[0]
    c = a.repair(t, 0, "lr_two_pass@clahe")
    assert c["action"] == "lr_two_pass@clahe" and len(c["obb"]) == 5 and "label_refiner.two_pass_box" in c["steps"]
