#!/usr/bin/env python3
"""RECLAIM v3 human-verification server (local, token-authenticated; Python stdlib HTTP server).

  python gui/server.py --bucket cowc_feedback_pool --round R1            # dev feedback (proposals shown)
  python gui/server.py --bucket cowc_reference_utah --round R1           # blinded reference (no proposals)
The bucket fixes the session mode (agent/core_v3.BUCKET_MODES); blinded sessions never receive candidates,
Label Refiner boxes, rankings or f from this server (enforced in AgentV3 and again here).
"""
import hmac, json, secrets, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import cv2
from agent.core_v3 import AgentV3, BlindedViolation, PolicyLeakError

STATIC = Path(__file__).resolve().parent / "static"
STATIC_FILES = ("/v3.js", "/v3.css")


def make_handler_v3(agent, token):
    class H(BaseHTTPRequestHandler):
        server_version = "RECLAIM-v3/0.1"
        def log_message(self, *a):
            pass
        def _auth(self, q):
            t = self.headers.get("X-Reclaim-Token") or (q.get("token") or [""])[0]
            return hmac.compare_digest(t, token)
        def _send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'")
            self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path in STATIC_FILES:
                return self._send(200, (STATIC / u.path[1:]).read_bytes(), "application/javascript" if u.path.endswith(".js") else "text/css")
            if not self._auth(q):
                return self._send(401, {"error": "missing or invalid session token"})
            try:
                if u.path in ("/", "/v3", "/v3.html"):
                    return self._send(200, (STATIC / "v3.html").read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/v3/session":
                    return self._send(200, agent.summary())
                if u.path == "/api/v3/tiles":
                    return self._send(200, agent.tiles_ranked((q.get("order") or ["tile_completion"])[0]))
                if u.path == "/api/v3/tile":
                    return self._send(200, agent.tile_view(q["tile"][0]))
                if u.path == "/api/v3/candidates":
                    if agent.blinded or agent.conventional:
                        return self._send(403, {"error": "agent proposals are hidden in this session mode/arm"})
                    return self._send(200, agent.candidates(q["tile"][0], int(q["obj"][0])))
                if u.path == "/api/v3/image":
                    ok, png = cv2.imencode(".png", agent.img(q["tile"][0]))
                    return self._send(200, png.tobytes(), "image/png")
                return self._send(404, {"error": "not found"})
            except (BlindedViolation, PolicyLeakError) as e:
                return self._send(403, {"error": f"{type(e).__name__}: {e}"})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        def do_POST(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if not self._auth(q):
                return self._send(401, {"error": "missing or invalid session token"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                return self._send(413, {"error": "too large"})
            try:
                d = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/v3/decide":
                    return self._send(200, agent.decide(d["tile"], int(d["obj"]), d["decision"], d.get("obb"), d.get("action"),
                                                        d.get("timing"), d.get("note", "")))
                if u.path == "/api/v3/add_missing":
                    return self._send(200, agent.add_missing(d["tile"], d["obb"], d.get("timing"), d.get("note", "")))
                if u.path == "/api/v3/add_independent_ref":
                    return self._send(200, agent.add_independent_ref(d["tile"], d["obb"], d.get("timing"), d.get("note", "")))
                if u.path == "/api/v3/overlay_event":
                    return self._send(200, agent.log_overlay_event(d["tile"], bool(d["visible"]), d.get("timing")))
                if u.path == "/api/v3/session_event":
                    return self._send(200, agent.log_session_event(d.get("tile"), d["decision"], d.get("timing"), d.get("note", "")))
                if u.path == "/api/v3/complete_tile":
                    return self._send(200, agent.complete_tile(d["tile"], d.get("timing"), allow_point_free=bool(d.get("allow_point_free", False))))
                if u.path == "/api/v3/policy/update":
                    return self._send(200, agent.policy_update(d.get("note", "")))
                return self._send(404, {"error": "not found"})
            except (BlindedViolation, PolicyLeakError) as e:
                return self._send(403, {"error": f"{type(e).__name__}: {e}"})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
    return H


def serve_v3(port=8765, bucket="cowc_feedback_pool", round_id="R1", staged_manifest=None, use_sam=True, token=None, workdir=None,
             block=True, annotator="bridgit", pass_id=None, session_mode=None, eagle_tiles=None, tiles=None, prefetch=True,
             protocol_arm="standard", arm_half=None):
    token = token or secrets.token_urlsafe(24)
    agent = AgentV3(bucket, round_id, staged_manifest=staged_manifest, workdir=workdir, use_sam=use_sam, annotator=annotator,
                    pass_id=pass_id, session_mode=session_mode, eagle_tiles=eagle_tiles, tiles=tiles, prefetch=prefetch,
                    protocol_arm=protocol_arm, arm_half=arm_half)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler_v3(agent, token))
    if not block:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd, agent, token
    s = agent.summary()
    c = s["canonical"]
    print(f"[RECLAIM v3] bucket={s['bucket']} mode={s['session_mode']} blinded={s['blinded']} round={s['round_id']} pass={s['pass_id']} "
          f"tiles={s['tiles']} log={s['log']} policy={s['policy']}", flush=True)
    print(f"[RECLAIM v3] canonical partition manifest {c['manifest_version']} sha256={c['sha256']} partition={c['canonical_partition']} "
          f"loaded source mosaics={s['tile_source_mosaics']} quarantined_skipped={s['quarantined_records_skipped']}", flush=True)
    print(f"RECLAIM v3 Human Verification on http://127.0.0.1:{port}/?token={token}", flush=True)
    httpd.serve_forever()
