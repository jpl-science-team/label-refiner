"""RECLAIM v3.3.6 pre-Step-3 audit fixes: blinded Tab bypass, delayed-save navigation race,
inactive-tile active-box counters, failed-POST wall-time restoration. Real headless Chrome tests."""
import sys
import time
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test_v3_3_browser_timing import _SimpleCDP, _find_chrome, _free_port, _launch_headless_chrome, _make_synth_agent

_DRAG_JS = """((x0, y0, x1, y1) => {
  const cv = document.getElementById('cv'), r = cv.getBoundingClientRect(), sx = r.width / cv.width, sy = r.height / cv.height;
  const ev = (t, x, y, tgt) => tgt.dispatchEvent(new PointerEvent(t, {bubbles:true, clientX: r.left + x*sx, clientY: r.top + y*sy, pointerId: 1}));
  ev('pointerdown', x0, y0, cv); ev('pointermove', x1, y1, cv); ev('pointerup', x1, y1, window);
})(%s)"""
_CLICK_JS = """((x, y) => {
  const cv = document.getElementById('cv'), r = cv.getBoundingClientRect(), sx = r.width / cv.width, sy = r.height / cv.height;
  cv.dispatchEvent(new PointerEvent('pointerdown', {bubbles:true, clientX: r.left + x*sx, clientY: r.top + y*sy, pointerId: 1}));
})(%s)"""


class _Browser:
    def __init__(self, ag, token):
        import threading
        from http.server import ThreadingHTTPServer
        from gui.server_v3 import make_handler_v3
        self.ag = ag
        self.port = _free_port()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), make_handler_v3(ag, token))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.proc, (ws, self.udir) = _launch_headless_chrome(_free_port())
        self.cdp = _SimpleCDP(ws)
        self.cdp.call("Page.enable"); self.cdp.call("Runtime.enable")
        self.cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{self.port}/?token={token}"})
        self.wait_loaded()

    def js(self, expr):
        return self.cdp.eval_js(expr)

    def wait_loaded(self):
        for _ in range(300):
            if self.js("Boolean(typeof T !== 'undefined' && T && document.getElementById('tileName').textContent && document.getElementById('tileLoading').classList.contains('hidden') && !tileLoadInFlight)"):
                return
            time.sleep(0.05)
        raise AssertionError("tile did not load")

    def wait_idle(self):
        for _ in range(300):
            if self.js("busyPosts === 0 && !tileLoadInFlight && !document.body.classList.contains('busy')"):
                time.sleep(0.1)
                return
            time.sleep(0.05)
        raise AssertionError("UI did not become idle")

    def key(self, k):
        self.js(f"window.dispatchEvent(new KeyboardEvent('keydown', {{key: '{k}', bubbles: true}}))")

    def draw(self, coords):
        self.js(_DRAG_JS % ", ".join(str(c) for c in coords))

    def click(self, x, y):
        self.js(_CLICK_JS % f"{x}, {y}")
        time.sleep(0.2)

    def add_box(self, coords):
        self.key("r")
        assert self.js("editKind") == "indep_ref"
        self.draw(coords)
        self.key("Enter")
        self.wait_idle()

    def view(self):
        return self.js("JSON.stringify({tx: view.tx, ty: view.ty, scale: view.scale})") if self.js("typeof view !== 'undefined'") else self.js("JSON.stringify({zoom: zoom, c: ctr(), k: k()})")

    def close(self):
        import shutil
        self.cdp.close(); self.httpd.shutdown(); self.proc.terminate(); shutil.rmtree(self.udir, ignore_errors=True)


def _tile_ids(b):
    return b.js("tiles.map(t => t.tile_id)")


chrome_only = pytest.mark.skipif(_find_chrome() is None, reason="Headless Chrome not available on this host")


def test_blinded_tab_and_nav_guard_wiring():
    js = (ROOT / "gui/static/v3.js").read_text(encoding="utf-8")
    assert "const wo = T.work_order; if (wo.length) select(" not in js
    assert "const wo = selectableObjects(T);" in js
    assert "function selectableObjects(tile)" in js
    assert "function staleResponse(reqNavSeq, reqTileId, r)" in js
    assert "li.onclick = () => { if (navBlocked(t.tile_id)) return; openTile(t.tile_id); };" in js


@chrome_only
def test_real_browser_blinded_tab_never_selects_hidden_cowc_points(tmp_path):
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    assert ag.blinded
    b = _Browser(ag, "tab_tok")
    try:
        assert b.js("Boolean(T.blinded)") and b.js("showRefPoints") is False
        hidden = b.js("T.objects.filter(o => o.point_source !== 'independent_unanchored' && o.point_source !== 'human_added').length")
        assert hidden > 0 and b.js("T.work_order.length") > 0, "tile needs hidden undecided COWC points"
        # Programmatic selection of a hidden point is refused
        hidden_obj = b.js("T.work_order[0]")
        v0 = b.view()
        b.js(f"select({hidden_obj})")
        assert b.js("sel") is None
        assert b.view() == v0
        # Tab with 0 saved boxes selects nothing and does not move/zoom the view
        for _ in range(4):
            b.key("Tab")
            time.sleep(0.1)
            assert b.js("sel") is None, "Tab selected a hidden COWC point"
            assert b.view() == v0, "Tab moved the view onto a hidden COWC point"
        # M with nothing selected refuses to enter edit mode
        b.key("m")
        assert b.js("editKind") is None
        assert b.js("document.getElementById('editBox').classList.contains('hidden')")
        assert "Click a saved box first" in b.js("document.getElementById('msg').textContent")
        # One saved box: Tab cycles only that box, never hidden COWC points
        b.add_box((200, 200, 260, 200))
        saved = b.js("T.objects.filter(o => isActiveSavedBox(o)).map(o => o.obj)")
        assert len(saved) == 1
        b.js("sel = null")
        for _ in range(5):
            b.key("Tab")
            time.sleep(0.1)
            assert b.js("sel") == saved[0], (b.js("sel"), saved)
        # M edits the saved box
        b.key("m")
        assert b.js("editKind") == "edit"
        b.key("Escape")
        assert b.js("editKind") is None
        # Programmatic select of hidden point still refused after boxes exist
        b.js(f"select({hidden_obj})")
        assert b.js("sel") == saved[0]
        # Even if a hidden point were somehow selected, M refuses to edit it
        b.js(f"sel = {hidden_obj}")
        b.key("m")
        assert b.js("editKind") is None
        b.js("document.getElementById('editBlindBox').click()")
        assert b.js("editKind") is None
        # Remove the saved box with N: Tab again selects nothing
        b.js(f"sel = {saved[0]}")
        b.key("n")
        b.wait_idle()
        b.js("sel = null")
        for _ in range(3):
            b.key("Tab")
            time.sleep(0.1)
            assert b.js("sel") is None
    finally:
        b.close()
    assert not [r for r in ag.log.records if r["kind"] == "object" and r["decision"] != "not_vehicle"], \
        "no object-indexed decision other than removing the saved box should exist"


@chrome_only
def test_real_browser_delayed_save_navigation_race_guarded(tmp_path):
    ag = _make_synth_agent("cowc_reference_utah", tmp_path, save_delay_s=1.0)
    b = _Browser(ag, "race_tok")
    try:
        ids = _tile_ids(b)
        assert len(ids) >= 2
        tile_a = b.js("T.tile_id")
        tile_b = [t for t in ids if t != tile_a][0]
        # Unsaved-edit guard: drawing an unsaved box blocks switching
        b.key("r"); b.draw((200, 200, 260, 200))
        assert b.js("editKind") == "indep_ref" and b.js("edit !== null")
        b.js(f"openTile({tile_b!r})")
        time.sleep(0.2)
        assert b.js("T.tile_id") == tile_a
        assert "Save (Enter) or cancel (Esc)" in b.js("document.getElementById('msg').textContent")
        idx_b = ids.index(tile_b)
        b.js(f"document.querySelectorAll('#tileList li')[{idx_b}].click()")
        time.sleep(0.2)
        assert b.js("T.tile_id") == tile_a
        assert b.js("editKind") == "indep_ref", "unsaved edit must survive the blocked navigation"
        # Delayed save in flight
        b.key("Enter")
        for _ in range(50):
            if b.js("busyPosts > 0"):
                break
            time.sleep(0.02)
        assert b.js("busyPosts > 0"), "save POST should be in flight"
        assert b.js("Array.from(document.querySelectorAll('#tileList li')).every(li => li.getAttribute('aria-disabled') === 'true')")
        b.js(f"document.querySelectorAll('#tileList li')[{idx_b}].click()")
        b.js(f"openTile({tile_b!r})")
        b.js("document.getElementById('nextTile').disabled || true")
        time.sleep(0.2)
        assert b.js("T.tile_id") == tile_a, "navigation during in-flight save must be blocked"
        assert "Wait for current save to finish" in b.js("document.getElementById('msg').textContent")
        b.wait_idle()
        assert b.js("T.tile_id") == tile_a
        assert b.js("blindedBoxCount(T)") == 1
        assert b.js("Array.from(document.querySelectorAll('#tileList li')).every(li => li.getAttribute('aria-disabled') === 'false')")
        # Switch to tile B normally
        b.js(f"openTile({tile_b!r})")
        b.wait_loaded()
        assert b.js("T.tile_id") == tile_b
        # Response-identity guard: simulate Tile A's delayed save response resolving after Tile B is displayed
        view_b = b.js("JSON.stringify(T.objects)")
        res = b.js(f"""(() => {{
          const fakeA = {{tile: Object.assign({{}}, T, {{tile_id: {tile_a!r}}})}};
          const cur = tileNavSeq;
          return JSON.stringify({{
            stale_old_seq: staleResponse(cur - 1, {tile_a!r}, fakeA),
            stale_other_tile: staleResponse(cur, {tile_b!r}, fakeA),
            stale_req_tile: staleResponse(cur, {tile_a!r}, {{tile: T}}),
            fresh: staleResponse(cur, {tile_b!r}, {{tile: T}}),
          }});
        }})()""")
        import json
        res = json.loads(res)
        assert res == {"stale_old_seq": True, "stale_other_tile": True, "stale_req_tile": True, "fresh": False}, res
        # End-to-end: delay Tile A's save response at the network level, force a switch to B while it is in flight
        # (bypassing the UI guard exactly as the pre-fix GUI allowed), and confirm T stays Tile B.
        b.js(f"openTile({tile_a!r})"); b.wait_loaded()
        assert b.js("T.tile_id") == tile_a
        b.js("""(() => {
          if (window.__origFetch) return;
          window.__origFetch = window.fetch;
          window.fetch = async (...a) => { const r = await window.__origFetch(...a);
            if (String(a[0]).includes('/api/v3/add_independent_ref')) { await new Promise(res => setTimeout(res, 1500)); }
            return r; };
        })()""")
        b.key("r"); b.draw((200, 320, 260, 320)); b.key("Enter")
        time.sleep(1.3)   # server has answered (1.0 s delay) but the browser response is still held by the fetch wrapper
        assert b.js("busyPosts > 0")
        b.js(f"tileLoadInFlight = false; busyPosts = 0; editKind = null; openTile({tile_b!r})")
        b.wait_loaded()
        assert b.js("T.tile_id") == tile_b
        time.sleep(1.8)   # Tile A's delayed response has now resolved
        assert b.js("T.tile_id") == tile_b, "stale Tile A save response overwrote Tile B"
        assert b.js("document.getElementById('tileName').textContent") == b.js("T.name")
        assert b.js("blindedBoxCount(T)") == 0
    finally:
        b.close()
    adds = [r for r in ag.log.records if r["decision"] == "add_independent_ref"]
    assert len(adds) == 2 and all(r["tile_id"] == adds[0]["tile_id"] for r in adds)


@chrome_only
def test_real_browser_inactive_tile_counter_shows_active_boxes(tmp_path):
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    b = _Browser(ag, "inact_tok")
    try:
        ids = _tile_ids(b)
        tile_a = b.js("T.tile_id")
        tile_b = [t for t in ids if t != tile_a][0]
        b.add_box((200, 200, 260, 200))
        b.add_box((200, 320, 260, 320))
        assert b.js("blindedBoxCount(T)") == 2
        b.click(252, 323)
        assert b.js("sel") is not None
        b.key("n")
        b.wait_idle()
        assert b.js("blindedBoxCount(T)") == 1
        b.js(f"openTile({tile_b!r})")
        b.wait_loaded()
        assert b.js("T.tile_id") == tile_b
        row_a = b.js("[...document.querySelectorAll('#tileList li')].map(li => [li.querySelector('.n').textContent, li.querySelector('.s').textContent])")
        name_a = b.js(f"tiles.find(t => t.tile_id === {tile_a!r}).name")
        txt = dict((n, s) for n, s in row_a)[name_a]
        assert txt == "1 box", (txt, row_a)
        q = b.js(f"tiles.find(t => t.tile_id === {tile_a!r})")
        assert q["active_boxes"] == 1 and q["decided"] == 2, q
    finally:
        b.close()


@chrome_only
def test_real_browser_failed_post_restores_wall_elapsed(tmp_path):
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    b = _Browser(ag, "wall_tok")
    try:
        b.js("""(() => { window.__origFetch = window.fetch;
          window.fetch = async (...a) => { if (String(a[0]).includes('/api/v3/add_independent_ref') && !window.__failedOnce) {
            window.__failedOnce = true; await new Promise(r => setTimeout(r, 300)); throw new TypeError('simulated network failure'); }
            return window.__origFetch(...a); }; })()""")
        b.js("flushPendingTiming('drain')")
        b.wait_idle()
        start = b.js("_tclk.segmentWallStart")
        time.sleep(0.4)
        b.key("r"); b.draw((200, 200, 260, 200)); b.key("Enter")
        b.wait_idle()
        assert b.js("Boolean(window.__failedOnce)")
        assert b.js("editKind") == "indep_ref", "failed save keeps the box open for retry"
        assert b.js("_tclk.segmentWallStart") == pytest.approx(start, abs=1.0), "failed POST dropped wall-clock segment start"
        b.key("Enter")
        b.wait_idle()
        rec = [r for r in ag.log.records if r["decision"] == "add_independent_ref"]
        assert len(rec) == 1
        t = rec[0]["timing"]
        comp = t["human_active_ms"] + t["blocking_wait_ms"] + t["system_overhead_ms"] + t["idle_break_ms"]
        assert t["wall_elapsed_ms"] >= 700, t
        assert t["wall_elapsed_ms"] + 50 >= comp, (t["wall_elapsed_ms"], comp)
    finally:
        b.close()


def test_atomic_tile_navigation_wiring():
    js = (ROOT / "gui/static/v3.js").read_text(encoding="utf-8")
    assert "const nextTile = await api(\"/api/v3/tile?tile=\" + encodeURIComponent(tid));" in js
    assert "const nextImg = await loadTileImage(tid);" in js
    assert "T = nextTile; img = nextImg;" in js
    assert "T = tv;" not in js


_STATE_JS = """JSON.stringify({tid: T && T.tile_id, name: T && T.name, dom: document.getElementById('tileName').textContent,
    prog: document.getElementById('tileProg').textContent, w: img ? img.naturalWidth : 0, h: img ? img.naturalHeight : 0,
    same: img === window.__imgA, loading: tileLoadInFlight, overlay: _tclk.overheadDepth, objs: T ? JSON.stringify(T.objects) : null,
    msg: document.getElementById('msg').textContent, loadingHidden: document.getElementById('tileLoading').classList.contains('hidden'),
    unlocked: Array.from(document.querySelectorAll('#tileList li')).every(li => li.getAttribute('aria-disabled') !== 'true')})"""


def _install_tile_fetch_wrapper(b, tile_b, mode):
    """Wrap window.fetch: Tile B /api/v3/tile metadata passes through (200); Tile B /api/v3/image fails per mode
    ('http500' -> HTTP 500 JSON, 'corrupt' -> HTTP 200 with undecodable image/png bytes, 'ok' -> pass through)."""
    b.js(f"""(() => {{
      if (!window.__origFetch) window.__origFetch = window.fetch;
      window.__imgFailMode = {mode!r}; window.__imgFailHits = 0;
      window.fetch = async (...a) => {{
        const u = String(a[0]);
        if (u.includes('/api/v3/image') && u.includes(encodeURIComponent({tile_b!r})) && window.__imgFailMode !== 'ok') {{
          window.__imgFailHits++;
          if (window.__imgFailMode === 'http500')
            return new Response(JSON.stringify({{error: 'injected image failure'}}), {{status: 500, headers: {{'Content-Type': 'application/json'}}}});
          return new Response(new Blob([new Uint8Array([137,80,78,71,1,2,3,4,5,6,7,8])], {{type: 'image/png'}}), {{status: 200, headers: {{'Content-Type': 'image/png'}}}});
        }}
        return window.__origFetch(...a);
      }};
    }})()""")


@chrome_only
def test_real_browser_image_fetch_failure_keeps_previous_tile(tmp_path):
    """Tile B metadata loads (200) but Tile B's image fails: the GUI must keep Tile A displayed AND targeted."""
    import json
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    b = _Browser(ag, "atomic_tok")
    try:
        ids = _tile_ids(b)
        assert len(ids) >= 2
        tile_a = b.js("T.tile_id")
        tile_b = [t for t in ids if t != tile_a][0]
        assert b.js("img.naturalWidth") > 0 and b.js("img.naturalHeight") > 0
        b.add_box((200, 200, 260, 200))
        idx_b = ids.index(tile_b)

        for mode in ("http500", "corrupt"):
            _install_tile_fetch_wrapper(b, tile_b, mode)
            b.js("window.__imgA = img")
            before = json.loads(b.js(_STATE_JS))
            assert before["tid"] == tile_a and before["dom"] == before["name"]
            if mode == "http500":
                b.js(f"document.querySelectorAll('#tileList li')[{idx_b}].click()")
            else:
                b.js(f"openTile({tile_b!r})")
            b.wait_idle()
            time.sleep(0.2)
            after = json.loads(b.js(_STATE_JS))
            assert b.js("window.__imgFailHits") >= 1, "injected image failure was not hit"
            assert after["tid"] == tile_a, (mode, "T switched to the tile whose image failed", after)
            assert after["same"] is True and after["w"] == before["w"] > 0 and after["h"] == before["h"] > 0, (mode, after)
            assert after["dom"] == before["dom"] and after["prog"] == before["prog"], (mode, before, after)
            assert after["objs"] == before["objs"], mode
            assert after["msg"].startswith("Failed to load tile image:"), (mode, after["msg"])
            assert after["loading"] is False and after["loadingHidden"] is True and after["unlocked"] is True, (mode, after)
            assert after["overlay"] == 0, (mode, "timing overhead depth stuck after failed load")
            # Annotating after the failed switch must save to Tile A, never Tile B
            n_before = len([r for r in ag.log.records if r["decision"] == "add_independent_ref"])
            b.add_box((200, 320, 260, 320) if mode == "http500" else (200, 420, 260, 420))
            assert b.js("T.tile_id") == tile_a
            adds = [r for r in ag.log.records if r["decision"] == "add_independent_ref"]
            assert len(adds) == n_before + 1, (mode, len(adds), n_before)
            assert adds[-1]["tile_id"] == tile_a, (mode, adds[-1]["tile_id"])

        # Recovery: once Tile B's image loads again, switching to Tile B works normally
        b.js("window.__imgFailMode = 'ok'")
        b.js(f"openTile({tile_b!r})")
        b.wait_loaded()
        assert b.js("T.tile_id") == tile_b
        assert b.js("document.getElementById('tileName').textContent") == b.js("T.name")
        assert b.js("img.naturalWidth") > 0
    finally:
        b.close()
    adds = [r for r in ag.log.records if r["decision"] == "add_independent_ref"]
    assert len(adds) == 3 and all(r["tile_id"] == adds[0]["tile_id"] for r in adds)


@chrome_only
def test_real_browser_initial_tile_image_failure_leaves_no_partial_tile(tmp_path):
    """If the very first tile's image fails there is no previous tile: nothing partial may be targeted."""
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from gui.server_v3 import make_handler_v3
    ag = _make_synth_agent("cowc_reference_utah", tmp_path)
    b = _Browser.__new__(_Browser)
    b.ag = ag
    b.port = _free_port()
    b.httpd = ThreadingHTTPServer(("127.0.0.1", b.port), make_handler_v3(ag, "init_tok"))
    threading.Thread(target=b.httpd.serve_forever, daemon=True).start()
    b.proc, (ws, b.udir) = _launch_headless_chrome(_free_port())
    b.cdp = _SimpleCDP(ws)
    b.cdp.call("Page.enable"); b.cdp.call("Runtime.enable")
    b.cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": """(() => { const of = window.fetch; window.__initFail = true;
      window.fetch = async (...a) => { if (window.__initFail && String(a[0]).includes('/api/v3/image'))
        return new Response(JSON.stringify({error: 'injected initial image failure'}), {status: 500, headers: {'Content-Type': 'application/json'}});
        return of(...a); }; })()"""})
    try:
        b.cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{b.port}/?token=init_tok"})
        for _ in range(200):
            if b.js("typeof tileLoadInFlight !== 'undefined' && !tileLoadInFlight && document.getElementById('msg').textContent.startsWith('Failed to load')"):
                break
            time.sleep(0.05)
        st = json.loads(b.js("JSON.stringify({t: T, img: img === null, loading: tileLoadInFlight, overlay: _tclk.overheadDepth, msg: document.getElementById('msg').textContent})"))
        assert st["t"] is None and st["img"] is True, st
        assert st["msg"].startswith("Failed to load tile image:") and "no tile is loaded" in st["msg"], st
        assert st["loading"] is False and st["overlay"] == 0, st
        b.key("r"); b.draw((200, 200, 260, 200)); b.key("Enter")
        time.sleep(0.3)
        assert not [r for r in ag.log.records if r["decision"] == "add_independent_ref"]
        # Retry succeeds once images load
        b.js("window.__initFail = false")
        b.js("openTile(tiles[0].tile_id)")
        b.wait_loaded()
        assert b.js("T.tile_id") == b.js("tiles[0].tile_id") and b.js("img.naturalWidth") > 0
    finally:
        b.close()
