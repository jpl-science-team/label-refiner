#!/usr/bin/env python3
"""RECLAIM Annotation Workbench — local, token-authenticated web GUI (Python stdlib HTTP server).

Security: binds to 127.0.0.1 only; the page and every API request need the session token (only the static
app.js/style.css code files are served without it),
given once as ?token=... in the URL and then sent by the page as the X-Reclaim-Token header.

Launch:
  /workspace/miniforge3/envs/reclaim/bin/python gui/server.py [--port 8765] [--pool A_agent_feedback] [--no-sam]
"""
import argparse, hmac, json, secrets, sys, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.core import Agent
from agent.tools import preprocess as P

STATIC = Path(__file__).resolve().parent / "static"

def make_handler(agent, token):
    class H(BaseHTTPRequestHandler):
        server_version = "RECLAIM/0.1"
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
            if u.path in ("/app.js", "/style.css"):   # static code only, no data: served without the token
                return self._send(200, (STATIC / u.path[1:]).read_bytes(), "application/javascript" if u.path.endswith(".js") else "text/css")
            if not self._auth(q):
                return self._send(401, {"error": "missing or invalid session token"})
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                if u.path in ("/app.js", "/style.css"):
                    return self._send(200, (STATIC / u.path[1:]).read_bytes(), "application/javascript" if u.path.endswith(".js") else "text/css")
                if u.path == "/api/samples":
                    sort = (q.get("sort") or ["alpha"])[0]
                    if sort not in ("alpha", "priority"):
                        return self._send(400, {"error": "sort must be alpha or priority"})
                    only = (q.get("only_flagged") or ["0"])[0].lower() in ("1", "true", "yes")
                    samples, tiles = agent.samples_and_tiles(sort, only)
                    return self._send(200, {"samples": samples, "tiles": tiles, "sort": sort, "only_flagged": only,
                                            "diagnosed_pool": agent.state.get("diagnosed_pool")})
                if u.path == "/api/sample":
                    return self._send(200, agent.sample(q["tile"][0], int(q["obj"][0])))
                if u.path == "/api/image":
                    tid = q["tile"][0]; view = (q.get("view") or ["original"])[0]
                    if view not in P.VIEWS:
                        return self._send(400, {"error": "unknown view"})
                    ok, png = cv2.imencode(".png", P.make_view(agent.img(tid), view))
                    return self._send(200, png.tobytes(), "image/png")
                if u.path == "/api/dashboard":
                    return self._send(200, agent.dashboard())
                if u.path == "/api/state":
                    return self._send(200, {"round": agent.state["round"], "policy_version": agent.model.version, "pool": agent.pool,
                                            "n_feedback": agent.memory.count(),
                                            "diagnosed_pool": agent.state.get("diagnosed_pool"),
                                            "startup_diagnose_pool": bool(getattr(agent, "startup_diagnose_pool", False))})
                return self._send(404, {"error": "not found"})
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
                if u.path == "/api/diagnose_pool":
                    return self._send(200, agent.diagnose_pool())
                if u.path == "/api/repair":
                    return self._send(200, {"candidate": agent.repair(d["tile"], int(d["obj"]), d.get("action"))})
                if u.path == "/api/feedback":
                    return self._send(200, agent.feedback(d["tile"], int(d["obj"]), d["decision"], d.get("failure_category"),
                                                          d.get("corrected_obb"), d.get("flags"), d.get("explanation", ""),
                                                          float(d.get("active_ms", 0)), d.get("candidate_version")))
                if u.path == "/api/policy/update":
                    return self._send(200, agent.policy_update(d.get("note", "")))
                if u.path == "/api/policy/rollback":
                    return self._send(200, agent.rollback(d["version"]))
                return self._send(404, {"error": "not found"})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
    return H

def serve(port=8765, pool="A_agent_feedback", use_sam=True, token=None, workdir=None, block=True, diagnose_pool=False):
    token = token or secrets.token_urlsafe(24)
    agent = Agent(pool=pool, use_sam=use_sam, workdir=workdir)
    agent.startup_diagnose_pool = bool(diagnose_pool)
    if diagnose_pool:
        summ = agent.diagnose_pool()
        print(f"[diagnose-pool] {summ['objects_diagnosed']} objects in {summ['tiles_diagnosed']} tiles, "
              f"{summ['runtime_s']} s, SAM calls {summ['sam_calls']}", flush=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(agent, token))
    if not block:
        th = threading.Thread(target=httpd.serve_forever, daemon=True); th.start()
        return httpd, agent, token
    tf = (workdir and Path(workdir) or ROOT) / "gui/session/token.txt"
    tf.parent.mkdir(parents=True, exist_ok=True); tf.write_text(token); tf.chmod(0o600)
    print(f"RECLAIM Annotation Workbench on http://127.0.0.1:{port}/?token={token}", flush=True)
    print("(localhost only; the token is also saved in gui/session/token.txt, mode 600)", flush=True)
    httpd.serve_forever()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--pool", default="A_agent_feedback", choices=["A_agent_feedback", "B_independent_validation", "C_downstream_detector_dev"])
    ap.add_argument("--diagnose-pool", action="store_true", help="run lightweight batch diagnosis (no SAM) at startup and open the priority queue")
    ap.add_argument("--no-sam", action="store_true", help="disable SAM-based repair procedures (classical tools only)")
    a = ap.parse_args()
    serve(a.port, a.pool, not a.no_sam, diagnose_pool=a.diagnose_pool)
