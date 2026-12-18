"""RECLAIM v3.3.1 real-browser timing validation & precedence regression tests.

Validates:
  1. evaluation/timing_v3.py precedence: zero-valued client blocking_wait_ms NEVER overrides positive
     measured server blocking_compute_ms; client + server blocking wait are reconciled via max() (no double-count);
     background_compute_ms stays strictly separate from blocking_wait_ms and total_workflow_ms.
  2. Real headless Chrome interaction against live gui/server_v3.py with deliberately injected
     image-load, candidate-computation, and save-POST delays across:
       (a) Dev feedback: tile load -> vehicle select -> candidate wait -> approve -> edit/save -> Next tile
       (b) Blinded point-free reference: tile load -> consecutive add_independent_ref saves -> complete tile -> Next tile
     Reconciles externally measured wall-clock elapsed time against logged total_workflow_ms and every
     non-overlapping component (human_decision_ms, human_editing_ms, blocking_wait_ms, system_overhead_ms, idle_break_ms).
"""
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.core_v3 import AgentV3
from evaluation.timing_v3 import extract_record_timing, summarize_timing
from gui.server_v3 import make_handler_v3
from http.server import ThreadingHTTPServer


# ------------------------------------------------------------------ minimal RFC 6455 CDP client (zero external deps)
class _SimpleCDP:
    def __init__(self, ws_url):
        assert ws_url.startswith("ws://")
        rest = ws_url[5:]
        hostport, path = rest.split("/", 1)
        host, port = hostport.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {hostport}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        assert b" 101 " in buf
        self._buf = buf.split(b"\r\n\r\n", 1)[1]
        self._id = 0

    def _recv_exact(self, n):
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("CDP socket closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _send_text(self, text):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        L = len(payload)
        if L < 126:
            header.append(0x80 | L)
        elif L < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", L))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", L))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self):
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            data = self._recv_exact(length)
            if opcode == 0x8:
                raise EOFError("CDP closed")
            if opcode == 0x9:  # ping -> pong
                self.sock.sendall(bytes([0x8A, 0x80]) + b"\x00\x00\x00\x00")
                continue
            if opcode == 0x1:
                return data.decode("utf-8")

    def call(self, method, params=None):
        self._id += 1
        cid = self._id
        self._send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self._recv_frame())
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error {method}: {msg['error']}")
                return msg.get("result", {})

    def eval_js(self, expr, await_promise=True):
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": await_promise})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def _find_chrome():
    for name in ("google-chrome", "chromium", "chromium-browser"):
        p = shutil.which(name)
        if p:
            return p
    return None


def _launch_headless_chrome(port):
    chrome = _find_chrome()
    if not chrome:
        return None, None
    udir = tempfile.mkdtemp(prefix="reclaim_cdp_")
    proc = subprocess.Popen(
        [
            chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
            "--disable-dev-shm-usage", f"--remote-debugging-port={port}",
            f"--user-data-dir={udir}", "about:blank",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ws_url = None
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1) as r:
                pages = json.loads(r.read().decode())
                for pg in pages:
                    if pg.get("type") == "page" and pg.get("webSocketDebuggerUrl"):
                        ws_url = pg["webSocketDebuggerUrl"]
                        break
            if ws_url:
                break
        except Exception:
            time.sleep(0.15)
    if not ws_url:
        proc.terminate()
        shutil.rmtree(udir, ignore_errors=True)
        raise RuntimeError("Headless Chrome failed to expose CDP debugger URL")
    return proc, (ws_url, udir)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_synth_agent(bucket, tmp_path, *, img_delay_s=0.0, cand_delay_s=0.0, save_delay_s=0.0, bg_ms=0.0):
    ag = AgentV3(bucket, "R1", workdir=tmp_path, use_sam=False)
    synth_dir = tmp_path / "synth_imgs"
    synth_dir.mkdir(parents=True, exist_ok=True)
    # Keep first 2 tiles so tests are fast and deterministic
    keep = sorted(ag.tiles)[:2]
    ag.tiles = {k: ag.tiles[k] for k in keep}
    for tid in keep:
        sp = synth_dir / f"{tid}.png"
        if not sp.exists():
            rng = np.random.default_rng(abs(hash(tid)) % (2**32))
            cv2.imwrite(str(sp), rng.integers(70, 180, size=(512, 512, 3), dtype=np.uint8))
        ag.tiles[tid]["img"] = str(sp)
        # Keep 3 objects per tile for crisp testing
        ag.tiles[tid]["objects"] = ag.tiles[tid]["objects"][:3]

    orig_img = ag.img
    def delayed_img(tid):
        if img_delay_s > 0:
            time.sleep(img_delay_s)
        return orig_img(tid)
    ag.img = delayed_img

    orig_cands = ag.candidates
    def delayed_cands(tid, i):
        if cand_delay_s > 0:
            time.sleep(cand_delay_s)
        res = orig_cands(tid, i)
        if cand_delay_s > 0 and "compute_timing" in res:
            res["compute_timing"]["blocking_compute_ms"] = max(res["compute_timing"].get("blocking_compute_ms", 0.0), cand_delay_s * 1000.0)
            res["compute_timing"]["candidate_compute_ms"] = max(res["compute_timing"].get("candidate_compute_ms", 0.0), cand_delay_s * 1000.0)
        return res
    ag.candidates = delayed_cands

    orig_decide = ag.decide
    def delayed_decide(*a, **kw):
        if save_delay_s > 0:
            time.sleep(save_delay_s)
        return orig_decide(*a, **kw)
    ag.decide = delayed_decide

    orig_indep = ag.add_independent_ref
    def delayed_indep(*a, **kw):
        if save_delay_s > 0:
            time.sleep(save_delay_s)
        return orig_indep(*a, **kw)
    ag.add_independent_ref = delayed_indep

    orig_comp = ag.complete_tile
    def delayed_comp(*a, **kw):
        if save_delay_s > 0:
            time.sleep(save_delay_s)
        return orig_comp(*a, **kw)
    ag.complete_tile = delayed_comp

    if bg_ms > 0:
        ag._bg_compute_ms = float(bg_ms)
    return ag


# ------------------------------------------------------------------ 1. Unit tests for timing_v3.py precedence
def test_timing_v3_client_zero_never_overrides_positive_server_blocking_compute():
    rec_zero_client = {
        "schema_version": "v3.3", "session_id": "s1", "kind": "object", "decision": "approve_candidate",
        "tile_id": "T1", "obj": 0, "ts": "2026-12-17T22:00:00-05:00",
        "timing": {"timing_schema": "v3.3", "human_decision_ms": 1500.0, "human_editing_ms": 0.0,
                   "human_active_ms": 1500.0, "blocking_wait_ms": 0.0, "system_overhead_ms": 200.0, "idle_break_ms": 0.0},
        "compute_timing": {"candidate_compute_ms": 480.0, "blocking_compute_ms": 480.0, "background_compute_ms": 900.0,
                           "sam_load_ms": 2100.0, "cache_status": "uncached"},
    }
    e = extract_record_timing(rec_zero_client)
    assert e["blocking_wait_ms"] == 480.0
    assert e["background_compute_ms"] == 900.0

    # When both client and server report blocking wait, reconcile via max() without double-counting
    rec_both = dict(rec_zero_client, timing=dict(rec_zero_client["timing"], blocking_wait_ms=530.0, client_measured_post_overhead=True))
    rec_both["compute_timing"] = dict(rec_zero_client["compute_timing"], server_save_ms=150.0)
    e2 = extract_record_timing(rec_both)
    assert e2["blocking_wait_ms"] == 530.0
    assert e2["system_overhead_ms"] == 200.0   # client_measured_post_overhead=True prevents double-counting server_save_ms

    tsum = summarize_timing([rec_zero_client])
    assert tsum["blocking_wait_ms"] == 480.0
    assert tsum["background_compute_ms"] == 900.0
    assert tsum["total_workflow_ms"] == 1500.0 + 480.0 + 200.0


# ------------------------------------------------------------------ 2. Real browser validation with injected delays
@pytest.mark.skipif(_find_chrome() is None, reason="Headless Chrome not available on this host")
def test_real_browser_dev_feedback_non_overlapping_timing_reconciliation(tmp_path):
    """Drive real headless Chrome through dev feedback with injected image-load (250ms),
    candidate-compute (500ms), and save-POST (350ms) delays + separate background compute (400ms)."""
    ag = _make_synth_agent("cowc_feedback_pool", tmp_path, img_delay_s=0.25, cand_delay_s=0.50, save_delay_s=0.35, bg_ms=400.0)
    srv_port = _free_port()
    token = "test_dev_tok"
    httpd = ThreadingHTTPServer(("127.0.0.1", srv_port), make_handler_v3(ag, token))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    cdp_port = _free_port()
    proc, info = _launch_headless_chrome(cdp_port)
    ws_url, udir = info
    cdp = _SimpleCDP(ws_url)
    try:
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        t_wall0 = time.perf_counter()
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{srv_port}/?token={token}"})

        # Wait until tile 1 image + vehicle 0 candidates finish loading
        for _ in range(240):
            ready = cdp.eval_js("Boolean(document.getElementById('candTbl').rows.length > 1 && document.getElementById('tileLoading').classList.contains('hidden'))")
            if ready:
                break
            time.sleep(0.05)
        assert ready, "Dev GUI did not finish loading tile + candidates"

        # Simulate ~250ms human decision time, then Approve vehicle 0 (350ms save POST + 500ms next candidate wait)
        time.sleep(0.25)
        cdp.eval_js('document.querySelector("button[data-d=approve_candidate]").click()', await_promise=False)
        for _ in range(120):
            ok = cdp.eval_js("document.getElementById('tileProg').textContent.startsWith('1/') && document.getElementById('candStatus').classList.contains('hidden') && !document.body.classList.contains('busy')")
            if ok:
                break
            time.sleep(0.05)
        assert ok, "Vehicle 0 approve + vehicle 1 candidate load did not complete"

        # Simulate ~200ms decision + ~250ms editing on vehicle 1, then Save Edit (350ms save POST + 500ms next candidate wait)
        time.sleep(0.20)
        cdp.eval_js("document.getElementById('startEdit').click()", await_promise=False)
        time.sleep(0.25)
        cdp.eval_js("document.getElementById('saveEdit').click()", await_promise=False)
        for _ in range(120):
            ok2 = cdp.eval_js("document.getElementById('tileProg').textContent.startsWith('2/') && document.getElementById('candStatus').classList.contains('hidden') && !document.body.classList.contains('busy')")
            if ok2:
                break
            time.sleep(0.05)
        assert ok2, "Vehicle 1 manual correction + vehicle 2 candidate load did not complete"

        # Navigate to Next tile (250ms image load + 500ms candidate wait) and flush tail timing
        first_tile_name = cdp.eval_js("document.getElementById('tileName').textContent")
        cdp.eval_js("document.getElementById('nextTile').click()", await_promise=False)
        for _ in range(120):
            ok3 = cdp.eval_js(f"document.getElementById('tileName').textContent !== {json.dumps(first_tile_name)} && document.getElementById('candStatus').classList.contains('hidden') && document.getElementById('tileLoading').classList.contains('hidden')")
            if ok3:
                break
            time.sleep(0.05)
        assert ok3, "Next tile navigation did not complete"

        cdp.eval_js("window.__reclaimFlushTiming('end_of_dev_session')")
        t_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    finally:
        cdp.close()
        httpd.shutdown()
        proc.terminate()
        shutil.rmtree(udir, ignore_errors=True)

    tsum = summarize_timing(ag.log.records)
    print(f"\n[REAL BROWSER DEV RECONCILIATION] wall={t_wall_ms:.1f}ms total_workflow={tsum['total_workflow_ms']:.1f}ms "
          f"(human_active={tsum['human_active_ms']:.1f}ms [dec={tsum['human_decision_ms']:.1f}, edit={tsum['human_editing_ms']:.1f}], "
          f"blocking_wait={tsum['blocking_wait_ms']:.1f}ms, system_overhead={tsum['system_overhead_ms']:.1f}ms, "
          f"idle={tsum['idle_break_ms']:.1f}ms; separate bg_compute={tsum['background_compute_ms']:.1f}ms)")

    # 4 candidate loads x 500ms = ~2000ms blocking wait (never zero, never wiped by select!)
    assert tsum["blocking_wait_ms"] >= 1800.0
    # 2 image loads x 250ms + 2 save POSTs x 350ms = ~1200ms system overhead (never wiped by select or Next tile!)
    assert tsum["system_overhead_ms"] >= 1050.0
    # Human decision & editing recorded separately without double-counting
    assert tsum["human_decision_ms"] >= 300.0
    assert tsum["human_editing_ms"] >= 200.0
    assert abs(tsum["human_active_ms"] - (tsum["human_decision_ms"] + tsum["human_editing_ms"])) < 1.0
    # Background compute preserved separately, NOT added to total_workflow_ms
    assert tsum["background_compute_ms"] == 400.0
    assert abs(tsum["total_workflow_ms"] - (tsum["human_active_ms"] + tsum["blocking_wait_ms"] + tsum["system_overhead_ms"])) < 1.0
    # Tight reconciliation against externally measured wall-clock elapsed time
    rel_err = abs(tsum["total_workflow_ms"] - t_wall_ms) / t_wall_ms
    assert rel_err < 0.15, f"Workflow time {tsum['total_workflow_ms']:.1f}ms diverged from wall {t_wall_ms:.1f}ms (rel_err={rel_err:.3f})"


@pytest.mark.skipif(_find_chrome() is None, reason="Headless Chrome not available on this host")
def test_real_browser_blinded_point_free_saves_and_tile_navigation(tmp_path):
    """Drive real headless Chrome through point-free blinded reference mode with injected image-load (250ms)
    and save-POST (350ms) delays across consecutive add_independent_ref saves, tile completion, and Next tile."""
    ag = _make_synth_agent("cowc_reference_utah", tmp_path, img_delay_s=0.25, cand_delay_s=0.0, save_delay_s=0.35)
    srv_port = _free_port()
    token = "test_ref_tok"
    httpd = ThreadingHTTPServer(("127.0.0.1", srv_port), make_handler_v3(ag, token))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    cdp_port = _free_port()
    proc, info = _launch_headless_chrome(cdp_port)
    ws_url, udir = info
    cdp = _SimpleCDP(ws_url)
    try:
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        t_wall0 = time.perf_counter()
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{srv_port}/?token={token}"})

        for _ in range(120):
            ready = cdp.eval_js("Boolean(document.getElementById('tileName').textContent && document.getElementById('tileLoading').classList.contains('hidden'))")
            if ready:
                break
            time.sleep(0.05)
        assert ready, "Blinded GUI did not finish loading tile 1"

        # Helper to simulate real pointer drag on canvas to draw an independent reference box
        def draw_and_save_box(x0, y0, x1, y1, edit_pause_s):
            cdp.eval_js("document.getElementById('startRef').click()", await_promise=False)
            cdp.eval_js(f"""(() => {{
              const cv = document.getElementById('cv');
              const r = cv.getBoundingClientRect();
              const sx = r.width / cv.width, sy = r.height / cv.height;
              cv.dispatchEvent(new PointerEvent('pointerdown', {{bubbles:true, clientX: r.left + {x0}*sx, clientY: r.top + {y0}*sy, pointerId: 1}}));
              cv.dispatchEvent(new PointerEvent('pointermove', {{bubbles:true, clientX: r.left + {x1}*sx, clientY: r.top + {y1}*sy, pointerId: 1}}));
              window.dispatchEvent(new PointerEvent('pointerup', {{bubbles:true, clientX: r.left + {x1}*sx, clientY: r.top + {y1}*sy, pointerId: 1}}));
            }})()""", await_promise=False)
            time.sleep(edit_pause_s)
            cdp.eval_js("document.getElementById('saveEdit').click()", await_promise=False)
            for _ in range(120):
                done = cdp.eval_js("!document.body.classList.contains('busy') && document.getElementById('editBox').classList.contains('hidden')")
                if done:
                    break
                time.sleep(0.05)
            assert done

        # Box 1 (~200ms decision + ~220ms edit + 350ms save POST)
        time.sleep(0.20)
        draw_and_save_box(120, 120, 160, 120, 0.22)
        # Box 2 (~180ms decision + ~220ms edit + 350ms save POST) — Box 1's 350ms save overhead MUST carry into Box 2!
        time.sleep(0.18)
        draw_and_save_box(240, 240, 280, 240, 0.22)

        # Complete tile (350ms save POST) and navigate to Next tile (250ms image load), then flush tail timing
        first_tile = cdp.eval_js("document.getElementById('tileName').textContent")
        cdp.eval_js("document.getElementById('completeTile').click()", await_promise=False)
        for _ in range(120):
            if cdp.eval_js("!document.body.classList.contains('busy') && document.getElementById('msg').textContent.includes('Tile complete')"):
                break
            time.sleep(0.05)
        cdp.eval_js("document.getElementById('nextTile').click()", await_promise=False)
        for _ in range(120):
            if cdp.eval_js(f"document.getElementById('tileName').textContent !== {json.dumps(first_tile)} && document.getElementById('tileLoading').classList.contains('hidden')"):
                break
            time.sleep(0.05)
        cdp.eval_js("window.__reclaimFlushTiming('end_of_blinded_session')")
        t_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    finally:
        cdp.close()
        httpd.shutdown()
        proc.terminate()
        shutil.rmtree(udir, ignore_errors=True)

    indep_recs = [r for r in ag.log.records if r["decision"] == "add_independent_ref"]
    assert len(indep_recs) == 2
    # Box 2 human active time MUST NOT be cumulative with Box 1 (each is ~400ms, not ~800ms)
    assert indep_recs[1]["timing"]["human_active_ms"] < 700.0
    # Box 1's 350ms save POST overhead MUST have been retained into Box 2's system_overhead_ms!
    assert indep_recs[1]["timing"]["system_overhead_ms"] >= 300.0

    tsum = summarize_timing(ag.log.records)
    print(f"\n[REAL BROWSER BLINDED RECONCILIATION] wall={t_wall_ms:.1f}ms total_workflow={tsum['total_workflow_ms']:.1f}ms "
          f"(human_active={tsum['human_active_ms']:.1f}ms [dec={tsum['human_decision_ms']:.1f}, edit={tsum['human_editing_ms']:.1f}], "
          f"blocking_wait={tsum['blocking_wait_ms']:.1f}ms, system_overhead={tsum['system_overhead_ms']:.1f}ms, "
          f"idle={tsum['idle_break_ms']:.1f}ms)")

    # 2 image loads x 250ms + 3 save POSTs x 350ms = ~1550ms system overhead
    assert tsum["system_overhead_ms"] >= 1400.0
    assert tsum["blocking_wait_ms"] == 0.0
    rel_err = abs(tsum["total_workflow_ms"] - t_wall_ms) / t_wall_ms
    assert rel_err < 0.15, f"Blinded workflow {tsum['total_workflow_ms']:.1f}ms diverged from wall {t_wall_ms:.1f}ms (rel_err={rel_err:.3f})"
