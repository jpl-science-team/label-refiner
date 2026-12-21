"""Regression: pilot_usability GUI tile loading.

The pilot page showed the tile list but a blank grey canvas, an empty tile header and no candidates when
/api/v3/tile was stuck behind the background SAM pre-fetch / candidate computation, which held the agent's
state lock. These tests check that v3.js parses and surfaces load errors, that the 8 pilot tiles, the tile
view, the tile image and the candidates load over HTTP, and that tile / image / queue requests stay fast
while a slow candidate computation or the pre-fetch is running."""
import json, shutil, socket, subprocess, threading, time, urllib.parse, urllib.request
from pathlib import Path

import cv2, numpy as np, pytest
from evaluation.metrics import obb_corners

ROOT = Path(__file__).resolve().parents[1]
PILOT = json.loads((ROOT / "manifests/canonical_partitions.json").read_text(encoding="utf-8"))["buckets"]["pilot_usability"]["tiles"]


def _port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _get(port, path, tok=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"X-Reclaim-Token": tok} if tok else {})
    t = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        b = r.read(); ct = r.headers["Content-Type"]
    return (json.loads(b) if ct.startswith("application/json") else b), ct, time.time() - t


def pilot_tiles(tmp):
    tiles = {}
    for k, name in enumerate(PILOT):
        img = np.full((256, 256, 3), 60, np.uint8); objs = []
        for j in range(3):
            o = [60 + 60 * j, 80 + 20 * k, 34, 14, 0.2 * j]
            cv2.fillPoly(img, [np.round(obb_corners(o)).astype(np.int32)], (200, 200, 200))
            objs.append({"point": [o[0] + 1.0, o[1] - 1.0], "point_source": "cowc_dot", "original_obb": [o[0] + 2, o[1] - 1, 38, 16, 0.2 * j],
                         "baseline_source": "lr_matched"})
        p = tmp / f"{name}.png"; cv2.imwrite(str(p), img)
        city = "Toronto_ISPRS" if name.startswith("Toronto") else "Selwyn_LINZ"
        src = name.split("_patch_")[0]
        tiles["cowc15__" + name] = {"tile_id": "cowc15__" + name, "name": name, "ds": "cowc15", "img": str(p), "w": 256, "h": 256,
                                    "city": city, "source_image": src, "partition": "pilot_excluded", "density_bin": "sparse(<10)",
                                    "objects": objs, "reference": None}
    return tiles


def test_v3_js_parses_and_reports_tile_load_errors():
    js = ROOT / "gui/static/v3.js"
    src = js.read_text(encoding="utf-8")
    node = shutil.which("node")
    if node:
        r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    # image decode failures must reject (not hang openTile), and startup / tile errors must be shown
    assert "im.onerror" in src
    assert "Could not open tile" in src and "Could not start session" in src
    html = (ROOT / "gui/static/v3.html").read_text(encoding="utf-8")
    assert 'id="tileLoading"' in html and "Loading tile…" in html
    assert 'id="candStatus"' in html and "Computing candidates (SAM)…" in src
    assert "setTileLoading(true" in src and 'setCandStatus("Computing candidates (SAM)…")' in src


def test_pilot_tile_image_and_candidates_load_while_candidates_compute(tmp_path):
    from gui.server_v3 import serve_v3
    tiles = pilot_tiles(tmp_path)
    port = _port()
    httpd, agent, tok = serve_v3(port, "pilot_usability", "P0", use_sam=False, workdir=tmp_path / "wd", block=False,
                                 tiles=tiles, prefetch=True, pass_id="p1")
    try:
        js, ct, _ = _get(port, "/v3.js")
        assert js == (ROOT / "gui/static/v3.js").read_bytes() and "javascript" in ct
        q, _, _ = _get(port, "/api/v3/tiles", tok)
        assert len(q["tiles"]) == 8
        tid = q["tiles"][0]["tile_id"]; qt = urllib.parse.quote(tid)

        # make candidate computation slow, as SAM is on a cold start
        slow = 3.0
        orig = agent._object_features
        def slow_features(*a, **k):
            time.sleep(slow); return orig(*a, **k)
        agent._object_features = slow_features
        agent.cands.clear()

        tv, _, _ = _get(port, f"/api/v3/tile?tile={qt}", tok)
        obj = tv["work_order"][0]
        result = {}
        th = threading.Thread(target=lambda: result.setdefault("c", _get(port, f"/api/v3/candidates?tile={qt}&obj={obj}", tok)))
        th.start(); time.sleep(0.5)          # candidate computation now running
        tv2, _, dt_tile = _get(port, f"/api/v3/tile?tile={qt}", tok)
        img, ict, dt_img = _get(port, f"/api/v3/image?tile={qt}", tok)
        _, _, dt_q = _get(port, "/api/v3/tiles", tok)
        th.join(60)
        assert len(tv2["objects"]) == 3
        assert ict == "image/png" and img[:4] == b"\x89PNG" and len(img) > 100
        assert max(dt_tile, dt_img, dt_q) < slow / 2, (dt_tile, dt_img, dt_q)
        c = result["c"][0]
        assert len(c["actions"]) == 12 and len(c["obbs"]) == 12 and c["rank_neural"]

        # background pre-fetch must not block tile loading either
        agent.fcache.clear()
        pf = threading.Thread(target=lambda: [agent.f_estimate(t, i) for t in tiles for i in range(3)])
        pf.start(); time.sleep(0.3)
        _, _, dt_tile = _get(port, f"/api/v3/tile?tile={qt}", tok)
        pf.join(120)
        assert dt_tile < slow / 2, dt_tile
    finally:
        httpd.shutdown()


def test_next_tile_skips_finished_tiles_and_editor_and_busy_ui_present():
    src = (ROOT / "gui/static/v3.js").read_text(encoding="utf-8")
    html = (ROOT / "gui/static/v3.html").read_text(encoding="utf-8")
    # Next tile searches forward for an unfinished tile, then wraps to earlier unfinished tiles
    assert "function nextUnfinishedTile()" in src and "if (!t.complete" in src
    assert "$(\"nextTile\").onclick = () => goNextUnfinished();" in src
    assert "All tiles in this session are complete!" in src
    node = shutil.which("node")
    if node:
        start = src.index("function nextUnfinishedTile()")
        end = src.index("async function goNextUnfinished()")
        script = ("let tiles, T;\n" + src[start:end] + "\n"
                  "const mk = c => c.map((x, i) => ({tile_id: 't' + i, complete: x}));\n"
                  "tiles = mk([false, true, false, true]); T = {tile_id: 't0'}; if (nextUnfinishedTile().tile_id !== 't2') throw 'forward';\n"
                  "T = {tile_id: 't2'}; if (nextUnfinishedTile().tile_id !== 't0') throw 'wrap';\n"
                  "tiles = mk([true, true, false]); T = {tile_id: 't2'}; if (nextUnfinishedTile() !== null) throw 'only current unfinished';\n"
                  "tiles = mk([true, true]); T = {tile_id: 't1'}; if (nextUnfinishedTile() !== null) throw 'all complete';\n"
                  "console.log('NEXT_OK');\n")
        r = subprocess.run([node, "-e", script], capture_output=True, text=True)
        assert r.returncode == 0 and "NEXT_OK" in r.stdout, r.stderr
    # OBB editor handles: move inside, rotation knob, 4 edge handles, rotation buttons, readout
    for token in ("function editHandles()", "rotate:", "lenF", "widL", 'mode: hit', '"move"'):
        assert token in src, token
    for deg in ('data-rot="-5"', 'data-rot="-1"', 'data-rot="1"', 'data-rot="5"'):
        assert deg in html, deg
    assert "px @ " in src
    # busy indicator during in-flight POSTs + SAM candidate status
    assert 'id="busyBadge"' in html and "busyPosts" in src
    assert "Computing candidates (SAM)" in src
