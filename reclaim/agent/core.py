"""RECLAIM agent core used by the GUI: diagnosis -> procedure ranking (p_theta) -> live repair execution ->
human feedback -> persistent memory -> versioned policy update / rollback.

Real human feedback is stored with feedback_kind='human' in agent/memory/reclaim_memory.sqlite.
(The simulated screening uses its own in-process memory and never writes to this database.)
"""
import csv, json, threading, time
from pathlib import Path
import cv2, numpy as np
from reclaim_io import load_pool_tiles, load_manifest, canon
from evaluation.metrics import poly_iou
from agent.tools.library import ACTIONS, Context, run_action
from agent.tools import preprocess as P
from agent.diagnosis.descriptors import diagnose, descriptor_vector, FEATURE_NAMES
from agent.memory.store import Memory
from agent.policy.repair_effectiveness import RepairEffectivenessModel, next_version
from agent.learning.procedures import procedure_table, knn_experiences, can_auto_accept

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/reclaim_config.json").read_text())
DS_SETTINGS = {"eagle25": dict(gsd_m=0.25, lr_car=21, box_half=7, cop=True),
               "cowc15": dict(gsd_m=0.15, lr_car=30, box_half=None, cop=False),
               "cowc30": dict(gsd_m=0.30, lr_car=15, box_half=None, cop=False),
               "cowc60": dict(gsd_m=0.60, lr_car=7.5, box_half=None, cop=False)}
FAILURE_CATEGORIES = ["Shadow inclusion", "Segmentation leakage", "Low local contrast", "Intensity clipping",
                      "Orientation error", "Width/length overestimation", "Dense crowding", "Occlusion",
                      "Missing vehicle", "Other"]
DECISIONS = ["approve_repair", "keep_original", "manual_correction", "request_repair", "quarantine"]
HUMAN_COST = {"approve_repair": 1, "keep_original": 1, "manual_correction": 4, "request_repair": 1, "quarantine": 1}

def _contour(mask):
    if mask is None:
        return None
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).tolist() for c in cs] if cs else None

class Agent:
    def __init__(self, pool="A_agent_feedback", workdir=None, use_sam=True, session="default"):
        self.lock = threading.RLock()
        self.workdir = Path(workdir or ROOT)
        self.session = session
        man = load_manifest()
        ids = {t["tile_id"] for t in man["tiles"] if t["pool"] == pool}
        assert pool != "D_sealed_final_test"
        self.pool = pool
        self.tiles = {t["tile_id"]: t for t in load_pool_tiles() if t["tile_id"] in ids}
        self.use_sam = use_sam
        self._sam = None; self._adapters = {}
        self._imgs = {}
        self.memory = Memory(self.workdir / "agent/memory/reclaim_memory.sqlite")
        self.state_path = self.workdir / "gui/session/state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"round": 0, "objects": {}, "active_policy": "policy_v0"}
        self.vdir = self.workdir / "agent/policy/versions"
        self.model = self._load_or_init_policy()
        self.cand_cache = {}

    # ---------------- infrastructure ---------------------------------------------------------
    def _load_or_init_policy(self):
        p = self.vdir / f"{self.state['active_policy']}.json"
        if p.exists():
            if not any(v["version"] == self.state["active_policy"] for v in self.memory.policy_versions()):
                self.memory.log_policy(self.state["active_policy"], None, 0, p, "loaded from file")
            return RepairEffectivenessModel.load(p)
        m = RepairEffectivenessModel(list(ACTIONS), len(FEATURE_NAMES), tau=0.70, version="policy_v0")
        m.save(self.vdir); self.memory.log_policy("policy_v0", None, 0, self.vdir / "policy_v0.json", "uniform prior p=0.5")
        return m

    def save_state(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp"); tmp.write_text(json.dumps(self.state, indent=1)); tmp.replace(self.state_path)

    def log(self, rec):
        rec = dict(rec, ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"), session=self.session, policy_version=self.model.version, round=self.state["round"])
        p = self.workdir / "logs/interactions.jsonl"; p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def img(self, tile_id):
        if tile_id not in self._imgs:
            self._imgs[tile_id] = cv2.imread(self.tiles[tile_id]["img"])
        return self._imgs[tile_id]

    def adapter(self, ds):
        if not self.use_sam:
            return None
        if ds not in self._adapters:
            from agent.tools.segmentation import SamBackend, LabelRefinerAdapter
            if self._sam is None:
                self._sam = SamBackend()
            s = DS_SETTINGS[ds]
            self._adapters[ds] = LabelRefinerAdapter(self._sam, s["lr_car"], s["box_half"], s["cop"])
        return self._adapters[ds]

    def baseline_boxes(self, tile_id):
        from agent.tools.segmentation import yolo8_to_obb
        t = self.tiles[tile_id]; d = ROOT / "datasets/baseline/label_refiner_outputs" / t["ds"]
        lines = [l for l in (d / "labels" / f"{tile_id}.txt").read_text().split("\n") if l.strip()]
        rep = sorted([r for r in csv.DictReader(open(d / "refinement_report.csv")) if r["image"] == tile_id + ".png"], key=lambda r: int(r["box"]))
        return [yolo8_to_obb([float(v) for v in l.split()[1:9]], t["size"], t["size"]) for l in lines], rep

    def context(self, tile_id, i):
        t = self.tiles[tile_id]; s = DS_SETTINGS[t["ds"]]
        base, rep = self.baseline_boxes(tile_id)
        return Context(tile_id, self.img(tile_id), tuple(t["points"][i]), base[i], s["gsd_m"], 4.5 / s["gsd_m"],
                       [o for k, o in enumerate(base) if k != i], self.adapter(t["ds"])), rep[i]

    def oid(self, tile_id, i):
        return f"{tile_id}#{i}"

    # ---------------- agent operations -------------------------------------------------------
    def list_samples(self):
        out = []
        for tid, t in sorted(self.tiles.items()):
            for i in range(len(t["points"])):
                st = self.state["objects"].get(self.oid(tid, i), {})
                out.append({"tile_id": tid, "obj": i, "status": st.get("status", "unverified")})
        return out

    def _ensure(self, tile_id, i):
        oid = self.oid(tile_id, i)
        st = self.state["objects"].get(oid)
        ctx, rep = self.context(tile_id, i)
        if st is None:
            dg = diagnose(ctx.img, ctx.point, ctx.original_obb, ctx.gsd_m, ctx.car_len_px,
                          [p for k, p in enumerate(self.tiles[tile_id]["points"]) if k != i], rep["source"])
            st = {"status": "unverified", "diagnosis": dg, "tried": [], "candidate": None, "candidate_version": 0,
                  "baseline_source": rep["source"], "low_similarity": int(rep["low_similarity"]), "original_obb": ctx.original_obb}
            self.state["objects"][oid] = st
        if st["candidate"] is None:
            self._repair(tile_id, i, None, ctx)
        return st, ctx

    def _repair(self, tile_id, i, action, ctx):
        oid = self.oid(tile_id, i); st = self.state["objects"][oid]
        x = descriptor_vector(st["diagnosis"]["descriptors"])
        ranking, p = self.model.ranking(x, exclude=set(st["tried"]) | {"keep_original"})
        avail = [a for a in ranking if ctx.adapter is not None or not ACTIONS[a].__name__.startswith(("lr_", "a_sam", "a_shadow", "a_symmetric"))]
        if action is None:
            if not avail or len(st["tried"]) >= CFG["agent"]["max_repair_attempts"] + 3:
                return None
            action = avail[0]
        c = run_action(action, ctx)
        self.cand_cache[(oid, action)] = c
        st["tried"].append(action)
        st["candidate"] = {"action": action, "obb": [float(v) for v in c.obb], "steps": c.steps, "ok": c.ok,
                           "compute_cost": c.compute_cost, "mask_contour": _contour(c.mask), "p": p.get(action)}
        st["candidate_version"] += 1
        self.save_state()
        return st["candidate"]

    def sample(self, tile_id, i):
        with self.lock:
            st, ctx = self._ensure(tile_id, i)
            x = descriptor_vector(st["diagnosis"]["descriptors"])
            ranking, p = self.model.ranking(x)
            exps = self.memory.all()
            nn = knn_experiences(exps, x, descriptor_vector, k=3)
            table = procedure_table(exps)
            stop_hint = None
            best_untried = max([p[a] for a in ranking if a not in st["tried"] and a != "keep_original"] or [0])
            if len(st["tried"]) >= CFG["agent"]["max_repair_attempts"] and best_untried < CFG["agent"]["quarantine_if_best_pred_below"]:
                stop_hint = "Stopping policy: max repair attempts reached and no remaining procedure is predicted to succeed; consider quarantine."
            t = self.tiles[tile_id]
            return {"tile_id": tile_id, "obj": i, "n_obj": len(t["points"]), "pool": self.pool, "ds": t["ds"], "gsd_m": DS_SETTINGS[t["ds"]]["gsd_m"],
                    "point": t["points"][i], "original_obb": st["original_obb"], "candidate": st["candidate"],
                    "candidate_version": st["candidate_version"], "status": st["status"], "diagnosis": st["diagnosis"],
                    "tried": st["tried"], "ranking": [{"action": a, "p": round(p[a], 3), "status": table.get(f"{st['diagnosis']['suspected_failure']} | {a}", {}).get("status", "uncertain")} for a in ranking],
                    "prior_experiences": [{"distance": round(d, 3), "tile_id": e["tile_id"], "decision": e["decision"], "action": e["shown_action"],
                                           "category": e["human_failure_category"]} for d, e in nn],
                    "baseline_source": st["baseline_source"], "low_similarity": st["low_similarity"],
                    "neighbors": [{"obj": k, "point": q} for k, q in enumerate(t["points"]) if k != i],
                    "stop_hint": stop_hint, "policy_version": self.model.version, "round": self.state["round"],
                    "failure_categories": FAILURE_CATEGORIES, "views": list(P.VIEWS)}

    def repair(self, tile_id, i, action=None):
        with self.lock:
            st, ctx = self._ensure(tile_id, i)
            c = self._repair(tile_id, i, action, ctx)
            self.log({"event": "repair", "sample": self.oid(tile_id, i), "action": c and c["action"], "candidate_version": st["candidate_version"]})
            return c

    def all_candidates(self, tile_id, i):
        """Execute ALL K procedures for this object (cached) -> used for full-vector supervision."""
        oid = self.oid(tile_id, i); ctx, _ = self.context(tile_id, i)
        out = {}
        for a in ACTIONS:
            if (oid, a) not in self.cand_cache:
                try:
                    self.cand_cache[(oid, a)] = run_action(a, ctx)
                except Exception as e:  # SAM unavailable etc.
                    continue
            out[a] = [float(v) for v in self.cand_cache[(oid, a)].obb]
        return out

    def feedback(self, tile_id, i, decision, failure_category=None, corrected_obb=None, flags=None, explanation="", active_ms=0, candidate_version=None):
        assert decision in DECISIONS, decision
        with self.lock:
            st, ctx = self._ensure(tile_id, i)
            oid = self.oid(tile_id, i); x = descriptor_vector(st["diagnosis"]["descriptors"])
            cand = st["candidate"]; before = cand["obb"] if cand else None
            outcome_vector, shown_success, final = None, None, None
            if decision == "request_repair":
                newc = self._repair(tile_id, i, None, ctx)
                self.memory.add(session=self.session, feedback_kind="human", tile_id=tile_id, source_image=self.tiles[tile_id]["source_image"], obj_idx=i,
                                descriptors=st["diagnosis"]["descriptors"], suspected_failure=st["diagnosis"]["suspected_failure"],
                                human_failure_category=failure_category, original_obb=st["original_obb"], shown_action=cand and cand["action"],
                                shown_obb=before, previous_actions=st["tried"], decision=decision, shown_success=0,
                                compute_cost=cand and cand["compute_cost"], human_cost=HUMAN_COST[decision], active_ms=active_ms,
                                policy_version=self.model.version, explanation=explanation, flags=flags)
                self.log({"event": "feedback", "sample": oid, "decision": decision, "before": before, "after": newc and newc["obb"],
                          "candidate_version": st["candidate_version"], "active_ms": active_ms, "category": failure_category})
                self.save_state()
                return {"candidate": newc, "status": st["status"]}
            if decision == "approve_repair":
                final, shown_success = cand["obb"], 1; st["status"] = "verified_repaired"
            elif decision == "keep_original":
                final, shown_success = st["original_obb"], 0; st["status"] = "verified_original"
            elif decision == "manual_correction":
                assert corrected_obb is not None and len(corrected_obb) == 5
                final = canon(corrected_obb); shown_success = int(poly_iou(cand["obb"], final) >= self.model.tau) if cand else None
                cands = self.all_candidates(tile_id, i)          # FULL-VECTOR supervision r_i
                outcome_vector = {a: poly_iou(o, final) for a, o in cands.items()}
                st["status"] = "verified_corrected"
            elif decision == "quarantine":
                st["status"] = "quarantined"
            st["final_obb"] = final
            self.memory.add(session=self.session, feedback_kind="human", tile_id=tile_id, source_image=self.tiles[tile_id]["source_image"], obj_idx=i,
                            descriptors=st["diagnosis"]["descriptors"], suspected_failure=st["diagnosis"]["suspected_failure"],
                            human_failure_category=failure_category, original_obb=st["original_obb"], shown_action=cand and cand["action"],
                            shown_obb=before, previous_actions=st["tried"], candidates=None, decision=decision, corrected_obb=final if decision == "manual_correction" else None,
                            outcome_vector=outcome_vector, shown_success=shown_success, compute_cost=cand and cand["compute_cost"],
                            human_cost=HUMAN_COST[decision], active_ms=active_ms, policy_version=self.model.version,
                            explanation=explanation, flags=flags)
            self._export(oid, tile_id, i, decision, final, failure_category, flags)
            self.log({"event": "feedback", "sample": oid, "decision": decision, "before": before, "after": final,
                      "candidate_version": st["candidate_version"], "active_ms": active_ms, "category": failure_category, "flags": flags,
                      "full_vector_K": len(outcome_vector) if outcome_vector else 0})
            self.save_state()
            return {"status": st["status"], "outcome_vector": outcome_vector}

    def _export(self, oid, tile_id, i, decision, final, category, flags):
        d = self.workdir / "datasets"
        for sub in ("quarantined", "repaired", "verified"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        rec = {"sample": oid, "tile_id": tile_id, "obj": i, "decision": decision, "obb_xywhr_px": final, "category": category,
               "flags": flags, "policy_version": self.model.version, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if decision == "quarantine":
            p = d / "quarantined/quarantine_manifest.json"
            q = json.loads(p.read_text()) if p.exists() else {"note": "Quarantined items are never deleted.", "items": []}
            q["items"].append(rec); p.write_text(json.dumps(q, indent=1))
            return
        sub = "repaired" if decision == "approve_repair" else "verified"
        with open(d / sub / f"{sub}_annotations.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def policy_update(self, note=""):
        """Refit p_theta from ALL human experiences in memory; save as the next immutable version."""
        with self.lock:
            exps = [e for e in self.memory.all() if e["feedback_kind"] == "human"]
            m = RepairEffectivenessModel(list(ACTIONS), len(FEATURE_NAMES), tau=0.70, version=next_version(self.model.version))
            while (self.vdir / f"{m.version}.json").exists():
                m.version = next_version(m.version)
            for e in exps:
                x = descriptor_vector(e["descriptors"])
                if isinstance(e.get("outcome_vector"), dict):
                    m.add_full_vector(x, e["outcome_vector"])
                elif e.get("shown_action") and e.get("shown_success") is not None:
                    m.add_partial(x, e["shown_action"], bool(e["shown_success"]))
                    if e["decision"] == "keep_original":
                        m.add_partial(x, "keep_original", True)
            m.fit()
            path = m.save(self.vdir)
            self.memory.log_policy(m.version, self.model.version, len(exps), path, note)
            old = self.model.version
            self.model = m; self.state["active_policy"] = m.version; self.state["round"] += 1
            self.state.setdefault("round_stats", []).append(self.round_stats(exps, old))
            self.save_state()
            self.log({"event": "policy_update", "from": old, "to": m.version, "n_experiences": len(exps)})
            return {"from": old, "to": m.version, "n_examples": m.n_examples()}

    def rollback(self, version):
        with self.lock:
            p = self.vdir / f"{version}.json"
            if not p.exists():
                raise FileNotFoundError(version)
            old = self.model.version
            self.model = RepairEffectivenessModel.load(p); self.state["active_policy"] = version; self.save_state()
            self.log({"event": "rollback", "from": old, "to": version})
            return {"from": old, "to": version}

    def round_stats(self, exps, version):
        r = [e for e in exps if e["policy_version"] == version and e["decision"] != "request_repair"]
        return {"policy_version": version, "n_feedback": len(r),
                "approve_rate": (sum(e["decision"] == "approve_repair" for e in r) / len(r)) if r else None,
                "human_cost": sum(e["human_cost"] or 0 for e in r)}

    def dashboard(self):
        with self.lock:
            exps = self.memory.all()
            objs = self.state["objects"].values()
            cats = {}
            for e in exps:
                c = e.get("human_failure_category")
                if c:
                    cats[c] = cats.get(c, 0) + 1
            n_total = sum(len(t["points"]) for t in self.tiles.values())
            by_status = {}
            for o in objs:
                by_status[o["status"]] = by_status.get(o["status"], 0) + 1
            # complete-image recovery among tiles: every object verified (not quarantined/unverified)
            rec = 0
            for tid, t in self.tiles.items():
                if all(self.state["objects"].get(self.oid(tid, k), {}).get("status", "").startswith("verified") for k in range(len(t["points"]))):
                    rec += 1
            return {"round": self.state["round"], "policy_version": self.model.version, "pool": self.pool,
                    "n_objects": n_total, "n_tiles": len(self.tiles), "status_counts": by_status, "tiles_fully_verified": rec,
                    "n_experiences": len(exps), "human_cost_total": sum(e["human_cost"] or 0 for e in exps),
                    "active_ms_total": sum(e["active_ms"] or 0 for e in exps), "failure_categories": cats,
                    "procedures": sorted(procedure_table(exps).values(), key=lambda r: -r["successes"])[:20],
                    "round_stats": self.state.get("round_stats", []), "policy_versions": self.memory.policy_versions()}
