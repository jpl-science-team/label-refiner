"""Blinded-mode box editing (M): add_independent_ref -> select -> decide('reference_obb', revised) revises in place."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.core_v3 import AgentV3
from evaluation.reference_v3 import reconstruct_tile_references
from experiments.v3 import eval_human_rounds as E
from test_v3_3_e2e_audit import _ensure_synthetic_images
from test_v3_3_browser_timing import _SimpleCDP, _find_chrome, _free_port, _launch_headless_chrome, _make_synth_agent


def test_blinded_edit_revises_independent_box_in_place(tmp_path, monkeypatch):
    _ensure_synthetic_images(monkeypatch, tmp_path)
    ag = AgentV3("cowc_reference_utah", "R1", workdir=tmp_path, use_sam=False)
    tid = sorted(ag.tiles)[0]
    a = ag.add_independent_ref(tid, [120.0, 120.0, 30.0, 14.0, 0.1])
    b = ag.add_independent_ref(tid, [260.0, 240.0, 28.0, 13.0, 0.6])
    # Edit box A in place (as the GUI does after click + M + Enter)
    rev = [122.0, 119.0, 33.0, 15.0, 0.3]
    r = ag.decide(tid, a["obj"], "reference_obb", obb=rev)
    assert r["decision"] == "reference_obb"
    view = ag.tile_view(tid)
    oa = [o for o in view["objects"] if o["obj"] == a["obj"]][0]
    assert oa["final_obb"] == pytest.approx(rev, abs=1e-6)
    # second revision of the same box still stays one box
    rev2 = [123.0, 118.0, 34.0, 15.5, 0.35]
    ag.decide(tid, a["obj"], "reference_obb", obb=rev2)
    refs = E.load_reference(tmp_path / "logs/v3", "cowc_reference_utah", pass_id="p1")
    active = refs[tid]["active_refs"]
    assert len(active) == 2, [e["ref_id"] for e in active]
    got = sorted([tuple(round(v, 4) for v in e["obb"]) for e in active])
    assert tuple(round(v, 4) for v in rev2) in got
    assert len(refs[tid]["added"]) == 2
    # N removes a saved independent box without leaving a stale copy
    ag.decide(tid, b["obj"], "not_vehicle")
    refs = E.load_reference(tmp_path / "logs/v3", "cowc_reference_utah", pass_id="p1")
    assert len(refs[tid]["active_refs"]) == 1
    assert refs[tid]["active_refs"][0]["obb"] == pytest.approx(rev2, abs=1e-6)
    # Replay from disk gives the same state
    ag2 = AgentV3("cowc_reference_utah", "R1", workdir=tmp_path, use_sam=False)
    v2 = ag2.tile_view(tid)
    assert [o for o in v2["objects"] if o["obj"] == a["obj"]][0]["final_obb"] == pytest.approx(rev2, abs=1e-6)


def test_blinded_edit_ui_wiring():
    js = (ROOT / "gui/static/v3.js").read_text(encoding="utf-8")
    html = (ROOT / "gui/static/v3.html").read_text(encoding="utf-8")
    assert 'id="editBlindBox"' in html
    assert "#editBlindBox" in js and '$("editBlindBox").onclick' in js
    assert 'if (k === "m") return startEdit("edit");' in js
    assert "Click a saved box first, then press M to edit it" in js
    assert "insideObb(o.final_obb, p)" in js
    assert "click a saved box + M to adjust handles, N to remove" in js


@pytest.mark.skipif(_find_chrome() is None, reason="Headless Chrome not available on this host")
def test_real_browser_blinded_click_box_then_m_edits_in_place(tmp_path):
    import threading, time
    from http.server import ThreadingHTTPServer
    from gui.server_v3 import make_handler_v3
    import shutil
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    port = _free_port(); token = "edit_tok"
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler_v3(ag, token))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    proc, (ws, udir) = _launch_headless_chrome(_free_port())
    cdp = _SimpleCDP(ws)
    try:
        cdp.call("Page.enable"); cdp.call("Runtime.enable")
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{port}/?token={token}"})
        for _ in range(200):
            if cdp.eval_js("Boolean(document.getElementById('tileName').textContent && document.getElementById('tileLoading').classList.contains('hidden'))"):
                break
            time.sleep(0.05)
        # Draw one independent box from (200,200) to (260,200)
        cdp.eval_js("document.getElementById('startRef').click()", await_promise=False)
        cdp.eval_js("""(() => {
          const cv = document.getElementById('cv'), r = cv.getBoundingClientRect(), sx = r.width / cv.width, sy = r.height / cv.height;
          const ev = (t, x, y, tgt) => tgt.dispatchEvent(new PointerEvent(t, {bubbles:true, clientX: r.left + x*sx, clientY: r.top + y*sy, pointerId: 1}));
          ev('pointerdown', 200, 200, cv); ev('pointermove', 260, 200, cv); ev('pointerup', 260, 200, window);
        })()""", await_promise=False)
        cdp.eval_js("document.getElementById('saveEdit').click()", await_promise=False)
        for _ in range(100):
            if cdp.eval_js("!document.body.classList.contains('busy') && document.getElementById('editBox').classList.contains('hidden')"):
                break
            time.sleep(0.05)
        # M with nothing selected must not enter edit mode
        cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'm', bubbles: true}))", await_promise=False)
        assert cdp.eval_js("document.getElementById('editBox').classList.contains('hidden')")
        # Click inside the saved box but far from its center point (>18 px): near the right end (252, 203)
        cdp.eval_js("""(() => {
          const cv = document.getElementById('cv'), r = cv.getBoundingClientRect(), sx = r.width / cv.width, sy = r.height / cv.height;
          cv.dispatchEvent(new PointerEvent('pointerdown', {bubbles:true, clientX: r.left + 252*sx, clientY: r.top + 203*sy, pointerId: 1}));
        })()""", await_promise=False)
        time.sleep(0.2)
        selected = cdp.eval_js("sel")
        assert selected is not None, "clicking inside a saved box did not select it"
        cdp.eval_js("document.getElementById('editBlindBox').click()", await_promise=False)
        assert not cdp.eval_js("document.getElementById('editBox').classList.contains('hidden')")
        # lengthen via W key a few times, then Enter
        for _ in range(3):
            cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'w', bubbles: true}))", await_promise=False)
        cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))", await_promise=False)
        for _ in range(100):
            if cdp.eval_js("!document.body.classList.contains('busy') && document.getElementById('editBox').classList.contains('hidden')"):
                break
            time.sleep(0.05)
    finally:
        cdp.close(); httpd.shutdown(); proc.terminate(); shutil.rmtree(udir, ignore_errors=True)
    recs = ag.log.records
    assert sum(1 for r in recs if r["decision"] == "add_independent_ref") == 1
    edits = [r for r in recs if r["kind"] == "object" and r["decision"] == "reference_obb"]
    assert len(edits) == 1 and edits[0].get("supersedes") is not None
    tid = recs[0]["tile_id"]
    refs = reconstruct_tile_references(recs)
    assert len(refs[tid]["active_refs"]) == 1
    orig = [r for r in recs if r["decision"] == "add_independent_ref"][0]["final_obb"]
    assert refs[tid]["active_refs"][0]["obb"][2] == pytest.approx(orig[2] + 6.0, abs=0.05)  # 3 x W (+2 px)



def test_blinded_r_always_adds_independent_box_wiring():
    """Blinded R / #startRef must never route to the 'ref' overwrite path; M stays the only edit path."""
    js = (ROOT / "gui/static/v3.js").read_text(encoding="utf-8")
    html = (ROOT / "gui/static/v3.html").read_text(encoding="utf-8")
    assert '$("startRef").onclick = () => startEdit("indep_ref");' in js
    assert 'if (k === "r") return startEdit("indep_ref");' in js
    assert 'sel !== null && showRefPoints ? "ref"' not in js
    assert 'startEdit("ref")' not in js
    assert 'if (k === "m") return startEdit("edit");' in js
    assert '$("editBlindBox").onclick = () => startEdit("edit");' in js
    # #startRef lives in the blinded-only button group
    assert '<button id="startRef"' in html


_DRAG_JS = """((x0, y0, x1, y1) => {
  const cv = document.getElementById('cv'), r = cv.getBoundingClientRect(), sx = r.width / cv.width, sy = r.height / cv.height;
  const ev = (t, x, y, tgt) => tgt.dispatchEvent(new PointerEvent(t, {bubbles:true, clientX: r.left + x*sx, clientY: r.top + y*sy, pointerId: 1}));
  ev('pointerdown', x0, y0, cv); ev('pointermove', x1, y1, cv); ev('pointerup', x1, y1, window);
})(%s)"""
_CLICK_JS = """((x, y) => {
  const cv = document.getElementById('cv'), r = cv.getBoundingClientRect(), sx = r.width / cv.width, sy = r.height / cv.height;
  cv.dispatchEvent(new PointerEvent('pointerdown', {bubbles:true, clientX: r.left + x*sx, clientY: r.top + y*sy, pointerId: 1}));
})(%s)"""


@pytest.mark.skipif(_find_chrome() is None, reason="Headless Chrome not available on this host")
def test_real_browser_blinded_r_with_overlay_and_selection_adds_new_box(tmp_path):
    """With 'Show original COWC points' checked and a saved box selected, R and #startRef add NEW boxes
    (add_independent_ref) instead of overwriting the selected object; M still edits the selected box."""
    import threading, time
    from http.server import ThreadingHTTPServer
    from gui.server_v3 import make_handler_v3
    import shutil
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    assert ag.blinded
    port = _free_port(); token = "r_tok"
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler_v3(ag, token))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    proc, (ws, udir) = _launch_headless_chrome(_free_port())
    cdp = _SimpleCDP(ws)

    def wait_saved():
        for _ in range(100):
            if cdp.eval_js("!document.body.classList.contains('busy') && document.getElementById('editBox').classList.contains('hidden')"):
                return
            time.sleep(0.05)
        raise AssertionError("edit was not saved")

    def key(k):
        cdp.eval_js(f"window.dispatchEvent(new KeyboardEvent('keydown', {{key: '{k}', bubbles: true}}))", await_promise=False)

    def draw(coords):
        cdp.eval_js(_DRAG_JS % ", ".join(str(c) for c in coords), await_promise=False)

    def click(x, y):
        cdp.eval_js(_CLICK_JS % f"{x}, {y}", await_promise=False)
        time.sleep(0.2)

    def n_added():
        return sum(1 for r in ag.log.records if r["decision"] == "add_independent_ref")

    try:
        cdp.call("Page.enable"); cdp.call("Runtime.enable")
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{port}/?token={token}"})
        for _ in range(200):
            if cdp.eval_js("Boolean(document.getElementById('tileName').textContent && document.getElementById('tileLoading').classList.contains('hidden'))"):
                break
            time.sleep(0.05)
        assert cdp.eval_js("Boolean(T && T.blinded)")
        # Box 1 via R: (200,200)-(260,200)
        key("r")
        assert cdp.eval_js("editKind") == "indep_ref"
        draw((200, 200, 260, 200)); key("Enter"); wait_saved()
        assert n_added() == 1
        # Turn on the original COWC points overlay (completeness audit)
        cdp.eval_js("(() => { const cb = document.getElementById('toggleRefPoints'); cb.checked = true; cb.dispatchEvent(new Event('change')); cb.blur(); })()", await_promise=False)
        for _ in range(100):
            if cdp.eval_js("showRefPoints === true && !document.body.classList.contains('busy')"):
                break
            time.sleep(0.05)
        assert cdp.eval_js("showRefPoints") is True
        # Select box 1 by clicking inside it, away from its center
        click(252, 203)
        sel1 = cdp.eval_js("sel")
        assert sel1 is not None, "clicking inside the saved box did not select it"
        # R with overlay on + selection -> must start a NEW independent box
        key("r")
        assert cdp.eval_js("editKind") == "indep_ref", "R routed to the overwrite path"
        draw((200, 320, 260, 320)); key("Enter"); wait_saved()
        assert n_added() == 2
        # Select box 1 again, then click #startRef -> must also add a NEW box
        click(252, 203)
        assert cdp.eval_js("sel") == sel1
        cdp.eval_js("document.getElementById('startRef').click()", await_promise=False)
        assert cdp.eval_js("editKind") == "indep_ref", "#startRef routed to the overwrite path"
        draw((200, 420, 260, 420)); key("Enter"); wait_saved()
        assert n_added() == 3
        # M on the selected box 1 still edits it in place
        click(252, 203)
        assert cdp.eval_js("sel") == sel1
        key("m")
        assert cdp.eval_js("editKind") == "edit"
        for _ in range(3):
            key("w")
        key("Enter"); wait_saved()
    finally:
        cdp.close(); httpd.shutdown(); proc.terminate(); shutil.rmtree(udir, ignore_errors=True)
    recs = ag.log.records
    assert n_added() == 3
    edits = [r for r in recs if r["kind"] == "object" and r["decision"] == "reference_obb"]
    assert len(edits) == 1 and edits[0]["obj"] == sel1, edits
    tid = recs[0]["tile_id"]
    refs = reconstruct_tile_references(recs)
    assert len(refs[tid]["active_refs"]) == 3
    # box 1 kept its place (only lengthened by M); boxes 2 and 3 are separate new boxes
    centers = sorted(round(e["obb"][1]) for e in refs[tid]["active_refs"])
    assert len(set(centers)) == 3, centers   # three separate boxes, none replaced another


def test_blinded_counter_wiring():
    """Blinded #tileProg and queue rows show an active-box count, never decided/n (which leaks hidden COWC points)."""
    js = (ROOT / "gui/static/v3.js").read_text(encoding="utf-8")
    assert 'tileProg").textContent = T.decided + "/" + T.n' not in js
    assert '"</span><span class=\'s\'>" + t.decided + "/" + t.n' not in js
    assert "function blindedBoxCount(tile)" in js
    assert "if (T && T.blinded) return boxWord(blindedBoxCount(T))" in js
    assert "if (S && S.blinded) {" in js
    # non-blinded display unchanged
    assert 'return T.decided + "/" + T.n' in js
    assert 'return t.decided + "/" + t.n' in js


@pytest.mark.skipif(_find_chrome() is None, reason="Headless Chrome not available on this host")
def test_real_browser_blinded_counter_shows_box_count(tmp_path):
    """Blinded counter: '0 boxes' on load, '3 boxes' after 3 independent boxes and after an M edit; no N/M slash."""
    import threading, time
    from http.server import ThreadingHTTPServer
    from gui.server_v3 import make_handler_v3
    import shutil
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    assert ag.blinded
    port = _free_port(); token = "cnt_tok"
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler_v3(ag, token))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    proc, (ws, udir) = _launch_headless_chrome(_free_port())
    cdp = _SimpleCDP(ws)

    def wait_saved():
        for _ in range(100):
            if cdp.eval_js("!document.body.classList.contains('busy') && document.getElementById('editBox').classList.contains('hidden')"):
                time.sleep(0.1)
                return
            time.sleep(0.05)
        raise AssertionError("edit was not saved")

    def key(k):
        cdp.eval_js(f"window.dispatchEvent(new KeyboardEvent('keydown', {{key: '{k}', bubbles: true}}))", await_promise=False)

    def draw(coords):
        cdp.eval_js(_DRAG_JS % ", ".join(str(c) for c in coords), await_promise=False)

    prog = lambda: cdp.eval_js("document.getElementById('tileProg').textContent")
    queue = lambda: cdp.eval_js("Array.from(document.querySelectorAll('#tileList li .s')).map(e => e.textContent).join('|')")
    cur_queue = lambda: cdp.eval_js("(document.querySelector('#tileList li.cur .s') || {textContent: ''}).textContent")

    try:
        cdp.call("Page.enable"); cdp.call("Runtime.enable")
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{port}/?token={token}"})
        for _ in range(200):
            if cdp.eval_js("Boolean(document.getElementById('tileName').textContent && document.getElementById('tileLoading').classList.contains('hidden'))"):
                break
            time.sleep(0.05)
        assert cdp.eval_js("Boolean(T && T.blinded)")
        hidden = cdp.eval_js("T.n")
        assert hidden > 0, "synthetic tile should have hidden COWC points for this check"
        assert prog() == "0 boxes", prog()
        q0 = queue()
        assert "/" not in q0, q0
        assert all(s.endswith("boxes") or s.endswith("box") for s in q0.split("|")), q0
        for coords in ((200, 200, 260, 200), (200, 320, 260, 320), (200, 420, 260, 420)):
            key("r")
            assert cdp.eval_js("editKind") == "indep_ref"
            draw(coords); key("Enter"); wait_saved()
        assert sum(1 for r in ag.log.records if r["decision"] == "add_independent_ref") == 3
        assert prog() == "3 boxes", prog()
        assert cur_queue() == "3 boxes", cur_queue()
        assert "/" not in queue(), queue()
        # M edit of box 1 in place: still 3 boxes (no double counting)
        cdp.eval_js(_CLICK_JS % "252, 203", await_promise=False)
        time.sleep(0.2)
        assert cdp.eval_js("sel") is not None
        key("m")
        assert cdp.eval_js("editKind") == "edit"
        for _ in range(3):
            key("w")
        key("Enter"); wait_saved()
        assert prog() == "3 boxes", prog()
        assert cur_queue() == "3 boxes", cur_queue()
        # Removing a box with N drops the active count (decided count would not)
        key("n")
        for _ in range(100):
            if prog() == "2 boxes":
                break
            time.sleep(0.05)
        assert prog() == "2 boxes", prog()
    finally:
        cdp.close(); httpd.shutdown(); proc.terminate(); shutil.rmtree(udir, ignore_errors=True)
