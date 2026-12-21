#!/usr/bin/env python3
"""RECLAIM Annotation Workbench — local, token-authenticated web GUI (Python stdlib HTTP server).

Security: binds to 127.0.0.1 only; the page and every API request need the session token (only the static
app.js/style.css code files are served without it),
given once as ?token=... in the URL and then sent by the page as the X-Reclaim-Token header.

Launch:
  /workspace/miniforge3/envs/reclaim/bin/python gui/server.py [--port 8765] [--pool A_agent_feedback] [--no-sam]
  # v2 primary COWC workflow: open a Label Refiner OUTPUT directory directly (images/ + YOLO-OBB labels/)
  /workspace/miniforge3/envs/reclaim/bin/python gui/server.py --lr-output-dir <refine_labels.py out_dir> --gsd-cm 15
  # v3 controlled human verification (frozen campaign buckets; see reports/RECLAIM_V3_HUMAN_PROTOCOL.md)
  /workspace/miniforge3/envs/reclaim/bin/python gui/server.py --bucket cowc_feedback_pool --round R1
  /workspace/miniforge3/envs/reclaim/bin/python gui/server.py --bucket cowc_reference_utah --round R1 --blinded-reference
"/" = full-tile Recovery view (v2 default); "/object" = the v1 per-vehicle Workbench.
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
            if u.path in ("/app.js", "/style.css", "/tile.js", "/tile.css"):   # static code only, no data: served without the token
                return self._send(200, (STATIC / u.path[1:]).read_bytes(), "application/javascript" if u.path.endswith(".js") else "text/css")
            if not self._auth(q):
                return self._send(401, {"error": "missing or invalid session token"})
            try:
                if u.path in ("/", "/tile", "/tile.html"):
                    return self._send(200, (STATIC / "tile.html").read_bytes(), "text/html; charset=utf-8")
                if u.path in ("/object", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/tiles":
                    order = (q.get("order") or ["tile_completion"])[0]   # v3: tile completion is the operational default
                    if order not in agent.TILE_ORDERS:
                        return self._send(400, {"error": "order must be one of " + ", ".join(agent.TILE_ORDERS)})
                    return self._send(200, {"order": order, "tiles": agent.tiles_ranked(order), "pool": agent.pool, "readonly": agent.readonly,
                                            "lr_manifest": agent.lr_manifest})
                if u.path == "/api/tile":
                    return self._send(200, agent.tile_view(q["tile"][0]))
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
                                            "startup_diagnose_pool": bool(getattr(agent, "startup_diagnose_pool", False)),
                                            "readonly": agent.readonly, "lr_manifest": agent.lr_manifest})
                return self._send(404, {"error": "not found"})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        def do_POST(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if not self._auth(q):
                return self._send(401, {"error": "missing or invalid session token"})
            if agent.readonly:
                return self._send(403, {"error": "read-only session (e.g. Vaihingen val demo): feedback, repairs and policy updates are disabled"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                return self._send(413, {"error": "too large"})
            try:
                d = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/diagnose_pool":
                    return self._send(200, agent.diagnose_pool())
                if u.path == "/api/tile/repair_all":
                    return self._send(200, agent.tile_repair_all(d["tile"], bool(d.get("only_flagged", False))))
                if u.path == "/api/tile/batch":
                    return self._send(200, agent.tile_batch(d["tile"], [int(i) for i in d["objs"]], d["decision"], float(d.get("active_ms", 0))))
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

def serve(port=8765, pool="A_agent_feedback", use_sam=True, token=None, workdir=None, block=True, diagnose_pool=False,
          dataset_dir=None, gsd_cm=15.0, allow_val=False, readonly=False):
    token = token or secrets.token_urlsafe(24)
    agent = Agent(pool=pool, use_sam=use_sam, workdir=workdir, dataset_dir=dataset_dir, gsd_cm=gsd_cm, allow_val=allow_val, readonly=readonly)
    if agent.lr_manifest:
        m = agent.lr_manifest
        print(f"[lr-output] {m['lr_output_dir']}: {m['tiles']} tiles, {m['objects']} boxes, partitions {m['partitions']}"
              + (" (READ-ONLY)" if agent.readonly else ""), flush=True)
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
    ap.add_argument("--lr-output-dir", "--dataset-dir", dest="lr_output_dir", default=None,
                    help="open a Label Refiner OUTPUT directory directly (images/ + YOLO-OBB labels/ [+ refinement_report.csv]); overrides --pool")
    ap.add_argument("--gsd-cm", type=float, default=15.0, help="ground sample distance of --lr-output-dir imagery (COWC = 15)")
    ap.add_argument("--allow-val", action="store_true", help="allow Vaihingen (val city) tiles; such sessions are forced read-only")
    ap.add_argument("--readonly", action="store_true", help="view only: feedback, repairs and policy updates disabled")
    # ---- RECLAIM v3 controlled human-verification system (see reports/RECLAIM_V3_HUMAN_PROTOCOL.md) ----
    ap.add_argument("--bucket", default=None, help="v3: frozen campaign bucket (cowc_feedback_pool, cowc_reference_utah, "
                    "cowc_reference_within_domain, pilot_usability, iaa_repeat, eagle_human_verification, eagle_blinded_agreement); "
                    "tiles and partitions come ONLY from manifests/canonical_partitions.json (no override flags)")
    ap.add_argument("--round", dest="round_id", default="R1", help="v3: feedback round id (one immutable log per bucket/round/pass)")
    ap.add_argument("--pass-id", default=None, help="v3: annotation pass (default p1; iaa_repeat bucket uses iaa_repeat)")
    ap.add_argument("--session-mode", default=None, help="v3: optional; must equal the bucket's frozen mode (or eval_audit for non-blinded buckets)")
    ap.add_argument("--blinded-reference", action="store_true", help="v3: assert that the bucket is a blinded reference bucket")
    ap.add_argument("--protocol-arm", default="standard", choices=["standard", "binary_verification", "complete_correction", "conventional_inspection"],
                    help="v3.2: protocol arm on cowc_feedback_pool (standard, binary_verification, complete_correction, conventional_inspection)")
    ap.add_argument("--arm-half", type=int, default=None, choices=[1, 2],
                    help="v3.2: counterbalanced half (1 or 2) for the ABCCBA 2-half timed protocol-arm schedule")
    ap.add_argument("--annotator", default="bridgit")
    a = ap.parse_args()
    if a.bucket:
        from gui.server_v3 import serve_v3
        from agent.core_v3 import BUCKET_MODES
        if a.blinded_reference and BUCKET_MODES.get(a.bucket) != "blinded_reference":
            raise SystemExit(f"--blinded-reference given but bucket {a.bucket} is not a blinded reference bucket")
        serve_v3(a.port, a.bucket, a.round_id, None, not a.no_sam, annotator=a.annotator, pass_id=a.pass_id,
                 session_mode=a.session_mode, protocol_arm=a.protocol_arm, arm_half=a.arm_half)
        raise SystemExit(0)
    serve(a.port, a.pool, not a.no_sam, diagnose_pool=a.diagnose_pool, dataset_dir=a.lr_output_dir, gsd_cm=a.gsd_cm,
          allow_val=a.allow_val, readonly=a.readonly)
