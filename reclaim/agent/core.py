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
    def __init__(self, pool="A_agent_feedback", workdir=None, use_sam=True, session="default", dataset_dir=None,
                 gsd_cm=15.0, allow_val=False, readonly=False):
        self.lock = threading.RLock()
        self.workdir = Path(workdir or ROOT)
        self.session = session
        self.readonly = bool(readonly)
        self.lr_manifest = None
        state_name = "state.json"
        if dataset_dir is not None:
            # v2: open a Label Refiner OUTPUT directory directly (images/ + YOLO-OBB labels/ [+ refinement_report.csv])
            from staging.lr_output import load_lr_output_dir
            tiles, self.lr_manifest = load_lr_output_dir(dataset_dir, gsd_cm=gsd_cm, allow_val=allow_val)
            ds = self.lr_manifest["ds_key"]
            DS_SETTINGS.setdefault(ds, dict(gsd_m=gsd_cm / 100.0, lr_car=4.5 / (gsd_cm / 100.0), box_half=None, cop=False))
            self.pool = "lr_output:" + Path(dataset_dir).resolve().name
            self.tiles = tiles
            if any(t["partition"] == "cowc_detector_dev_val" for t in tiles.values()):
                self.readonly = True
            import hashlib as _h
            state_name = "state_lr_" + _h.sha256(str(Path(dataset_dir).resolve()).encode()).hexdigest()[:12] + ".json"
        else:
            man = load_manifest()
            ids = {t["tile_id"] for t in man["tiles"] if t["pool"] == pool}
            assert pool != "D_sealed_final_test"
            self.pool = pool
            self.tiles = {t["tile_id"]: t for t in load_pool_tiles() if t["tile_id"] in ids}
        self.use_sam = use_sam
        self._sam = None; self._adapters = {}
        self._imgs = {}
        self.memory = Memory(self.workdir / "agent/memory/reclaim_memory.sqlite")
        self.state_path = self.workdir / "gui/session" / state_name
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
        t = self.tiles[tile_id]
        if "baseline_obbs" in t:
            return [list(o) for o in t["baseline_obbs"]], t["report"]
        d = ROOT / "datasets/baseline/label_refiner_outputs" / t["ds"]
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
    def list_samples(self, sort="alpha", only_flagged=False):
        """Default (sort="alpha", only_flagged=False) keeps the original order and fields, plus the new
        annotation fields. sort="priority" orders tiles by tile priority score (then vehicles by priority
        score, both highest first); tiles/vehicles are grouped so each tile is listed once.
        Returns a list (backwards compatible). Use samples_and_tiles() for the ranked tile summary."""
        return self.samples_and_tiles(sort, only_flagged)[0]

    def _diagnosis_fields(self, tid, i, rep=None):
        """Lightweight per-object diagnosis WITHOUT SAM. Uses the stored diagnosis if present."""
        oid = self.oid(tid, i)
        st = self.state["objects"].get(oid)
        t = self.tiles[tid]
        if st is not None and "diagnosis" in st:
            dg, src, low = st["diagnosis"], st.get("baseline_source", "sam"), int(st.get("low_similarity", 0))
        else:
            if rep is None:
                base, repall = self.baseline_boxes(tid)
            else:
                base, repall = rep
            s = DS_SETTINGS[t["ds"]]
            dg = diagnose(self.img(tid), t["points"][i], base[i], s["gsd_m"], 4.5 / s["gsd_m"],
                          [p for k, p in enumerate(t["points"]) if k != i], repall[i]["source"])
            src, low = repall[i]["source"], int(repall[i]["low_similarity"])
        baseline_flag = src in ("fallback", "corrected") or bool(low)
        suspected = dg["suspected_failure"] != "None suspected"
        return dg, src, low, baseline_flag, suspected, bool(baseline_flag or suspected)

    def diagnose_pool(self):
        """Diagnose every vehicle of every tile in the pool up front (lightweight descriptors + p_theta
        ranking). Makes ZERO SAM calls: no adapter is created and no repair candidate is generated;
        candidate generation stays lazy in _ensure()/_repair() when a vehicle is opened."""
        with self.lock:
            t0 = time.time()
            n_obj = 0; n_created = 0
            for tid in sorted(self.tiles):
                t = self.tiles[tid]
                rep = self.baseline_boxes(tid)
                for i in range(len(t["points"])):
                    oid = self.oid(tid, i)
                    dg, src, low, bflag, susp, flagged = self._diagnosis_fields(tid, i, rep)
                    x = descriptor_vector(dg["descriptors"])
                    ranking, p = self.model.ranking(x)
                    repairs = [a for a in ranking if a != "keep_original"]
                    p_best = float(max(p[a] for a in repairs)) if repairs else 0.5
                    st = self.state["objects"].get(oid)
                    if st is None:
                        st = {"status": "unverified", "diagnosis": dg, "tried": [], "candidate": None, "candidate_version": 0,
                              "baseline_source": src, "low_similarity": low, "original_obb": [float(v) for v in rep[0][i]]}
                        self.state["objects"][oid] = st; n_created += 1
                    elif "diagnosis" not in st:
                        st["diagnosis"] = dg
                    st.update({"suspected_failure": dg["suspected_failure"], "baseline_flagged": bflag, "suspected": susp,
                               "flagged": flagged, "p_best_repair": p_best, "p_keep_original": float(p.get("keep_original", 0.5)),
                               "diagnosed_policy": self.model.version})
                    # status, candidate, tried, verified geometry are intentionally left untouched
                    n_obj += 1
            summary = self.samples_and_tiles("priority")[1]
            rt = time.time() - t0
            self.state["diagnosed_pool"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pool": self.pool, "tiles": len(self.tiles),
                                            "objects": n_obj, "runtime_s": round(rt, 3), "policy_version": self.model.version}
            self.save_state()
            self.log({"event": "diagnose_pool", "pool": self.pool, "objects": n_obj, "runtime_s": round(rt, 3)})
            return {"pool": self.pool, "tiles_diagnosed": len(self.tiles), "objects_diagnosed": n_obj,
                    "new_state_entries": n_created, "runtime_s": round(rt, 3), "policy_version": self.model.version,
                    "flagged_objects": sum(x["tile_flagged_count"] for x in summary),
                    "suspected_objects": sum(x["tile_suspected_count"] for x in summary),
                    "sam_calls": int(self._sam is not None and getattr(self._sam, "encoder_calls", 0)),
                    "tiles_ranked": summary}

    def _priority_scores(self):
        """Recovery-aware priority per object (agent/verification/acquisition.recovery_aware_scores).
        Objects are re-scored under the CURRENT policy; verified/quarantined objects get score 0."""
        from agent.verification.acquisition import recovery_aware_scores
        from agent.learning.procedures import kmeans, assign
        recs = []
        for tid in sorted(self.tiles):
            t = self.tiles[tid]
            rep = None
            for i in range(len(t["points"])):
                st = self.state["objects"].get(self.oid(tid, i), {})
                if "diagnosis" in st:
                    dg = st["diagnosis"]
                    src, low = st.get("baseline_source", "sam"), int(st.get("low_similarity", 0))
                    bflag = src in ("fallback", "corrected") or bool(low)
                    susp = dg["suspected_failure"] != "None suspected"; flagged = bflag or susp
                else:
                    if rep is None:
                        rep = self.baseline_boxes(tid)
                    dg, src, low, bflag, susp, flagged = self._diagnosis_fields(tid, i, rep)
                status = st.get("status", "unverified")
                x = descriptor_vector(dg["descriptors"])
                ranking, p = self.model.ranking(x)
                repairs = [a for a in ranking if a != "keep_original"]
                p_best = float(max(p[a] for a in repairs)) if repairs else 0.5
                p_keep = float(p.get("keep_original", 0.5))
                recs.append({"id": self.oid(tid, i), "image": tid, "w_image": len(t["points"]), "x": x, "f": 1.0 - p_best,
                             "f_gui": 0.5 * (1.0 - p_keep) + 0.5 * (0.75 if flagged else 0.25),
                             "p_best": p_best, "verified": status != "unverified", "compute_cost": 1.0, "flagged": flagged,
                             "suspected_failure": dg["suspected_failure"], "baseline_flagged": bflag, "suspected": susp,
                             "status": status, "obj": i, "diagnosed": bool(st.get("diagnosed_policy") or "diagnosis" in st)})
        if recs:
            X = np.array([r["x"] for r in recs], float)
            mu, sd = X.mean(0), X.std(0) + 1e-6
            Xn = (X - mu) / sd
            C, _ = kmeans(Xn, k=min(6, len(recs)), seed=0)
            for r, c in zip(recs, assign(C, Xn)):
                r["cluster"] = int(c)
        sc = recovery_aware_scores(recs)
        for r in recs:
            base = float(sc.get(r["id"], 0.0))
            # recovery-aware score; flagged objects are surfaced ahead of unflagged ones at equal score
            r["priority_score"] = 0.0 if r["verified"] else base * (1.0 + 0.5 * r["flagged"]) + 1e-6 * r["f"] * (not r["verified"])
        return recs

    def samples_and_tiles(self, sort="alpha", only_flagged=False):
        assert sort in ("alpha", "priority"), sort
        recs = self._priority_scores()
        tiles = {}
        for r in recs:
            d = tiles.setdefault(r["image"], {"tile_id": r["image"], "tile_n_obj": 0, "tile_flagged_count": 0,
                                              "tile_suspected_count": 0, "tile_baseline_flagged_count": 0,
                                              "tile_unverified_count": 0, "tile_priority_score": 0.0})
            d["tile_n_obj"] += 1
            d["tile_flagged_count"] += int(r["flagged"]); d["tile_suspected_count"] += int(r["suspected"])
            d["tile_baseline_flagged_count"] += int(r["baseline_flagged"])
            d["tile_unverified_count"] += int(not r["verified"])
            d["tile_priority_score"] += r["priority_score"]
        for d in tiles.values():
            d["tile_priority_score"] = round(d["tile_priority_score"], 6)
        if sort == "priority":
            tile_order = sorted(tiles, key=lambda k: (-tiles[k]["tile_priority_score"], k))
            recs.sort(key=lambda r: (tile_order.index(r["image"]), -r["priority_score"], r["obj"]))
        else:
            tile_order = sorted(tiles)
            recs.sort(key=lambda r: (r["image"], r["obj"]))
        out = []
        for r in recs:
            if only_flagged and not r["flagged"]:
                continue
            row = {"tile_id": r["image"], "obj": r["obj"], "status": r["status"], "flagged": r["flagged"],
                   "baseline_flagged": r["baseline_flagged"], "suspected_failure": r["suspected_failure"],
                   "priority_score": round(r["priority_score"], 6), "p_best_repair": round(r["p_best"], 4),
                   "diagnosed": r["diagnosed"]}
            row.update({k: v for k, v in tiles[r["image"]].items() if k != "tile_id"})
            out.append(row)
        present = {r["tile_id"] for r in out}
        trank = [dict(tiles[k], rank=n + 1) for n, k in enumerate([k for k in tile_order if k in present])]
        return out, trank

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
            exps = self._memory_trainable()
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

    def _memory_trainable(self):
        """Procedural-memory experiences allowed to influence proposals or policy updates: ONLY canonical
        cowc_dev_feedback mosaics and the authorized EAGLE dev images. Unknown / conflicting sources fail closed."""
        import partitions as PART
        canon = PART.load_canonical()
        out = []
        for e in self.memory.all():
            part = canon.partition_of(e.get("source_image") or e["tile_id"])
            if part != canon.partition_of(e["tile_id"]):
                raise PART.PartitionError(f"memory experience {e.get('id')}: tile {e['tile_id']} conflicts with source {e.get('source_image')}")
            if part in ("cowc_dev_feedback", "eagle_authorized_dev"):
                out.append(e)
        return out

    def policy_update(self, note=""):
        """Refit p_theta from ALL human experiences in memory; save as the next immutable version."""
        with self.lock:
            exps = [e for e in self._memory_trainable() if e["feedback_kind"] == "human"]   # v3.1: canonical partitions gate procedural memory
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
            exps = self._memory_trainable()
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


    # ---------------- v2: full-tile inspection, correction and recovery ---------------------------------
    TILE_ORDERS = ("tile_completion", "recovery_deficit", "union_bound", "alpha")   # v3: tile_completion = operational default

    def _tile_records(self):
        recs = self._priority_scores()
        by = {}
        for r in recs:
            by.setdefault(r["image"], []).append(r)
        return recs, by

    def tiles_ranked(self, order="tile_completion"):
        """Tile queue. recovery_deficit: tile score = best greedy recovery-deficit value of its unverified objects
        (agent/verification/acquisition_v2), with f = the GUI cold-start estimate f_gui (policy + diagnosis flag);
        union_bound: v1 sum of recovery-aware priorities; tile_completion: fewest flagged unverified first; alpha."""
        from agent.verification.acquisition_v2 import recovery_deficit_scores, tile_completion_scores
        assert order in self.TILE_ORDERS, order
        with self.lock:
            recs, by = self._tile_records()
            rr = [dict(r, f=r["f_gui"]) for r in recs]
            rd = recovery_deficit_scores(rr)
            tc = tile_completion_scores(rr)
            out = []
            for tid, rs in by.items():
                unv = [r for r in rs if not r["verified"]]
                D = sum(r["f_gui"] for r in unv)
                row = {"tile_id": tid, "n": len(rs), "verified": len(rs) - len(unv), "flagged_unverified": sum(1 for r in unv if r["flagged"]),
                       "recovery_deficit": round(D, 3), "p_no_error_poisson": round(float(np.exp(-D)), 4),
                       "union_bound_rhat": round(max(0.0, 1.0 - sum(r["f"] for r in unv)), 4),
                       "partition": self.tiles[tid].get("partition"),
                       "score_recovery_deficit": round(max([rd[r["id"]] for r in unv] or [0.0]), 6),
                       "score_union_bound": round(sum(r["priority_score"] for r in rs), 6),
                       "score_tile_completion": round(max([tc[r["id"]] for r in unv] or [-1.0]), 6)}
                out.append(row)
            if order == "alpha":
                out.sort(key=lambda r: r["tile_id"])
            else:
                k = {"recovery_deficit": "score_recovery_deficit", "union_bound": "score_union_bound", "tile_completion": "score_tile_completion"}[order]
                out.sort(key=lambda r: (r["verified"] == r["n"], -r[k], r["tile_id"]))
            for n, r in enumerate(out):
                r["rank"] = n + 1
            return out

    def tile_view(self, tile_id):
        """All objects of one tile at once: original box, current candidate (if generated), status, flags, f."""
        with self.lock:
            t = self.tiles[tile_id]
            recs, by = self._tile_records()
            base, rep = self.baseline_boxes(tile_id)
            objs = []
            for r in sorted(by.get(tile_id, []), key=lambda r: r["obj"]):
                st = self.state["objects"].get(self.oid(tile_id, r["obj"]), {})
                cand = st.get("candidate")
                objs.append({"obj": r["obj"], "point": t["points"][r["obj"]], "original_obb": [float(v) for v in base[r["obj"]]],
                             "candidate": None if not cand else {"action": cand["action"], "obb": cand["obb"], "ok": cand.get("ok", True)},
                             "final_obb": st.get("final_obb"), "status": r["status"], "flagged": r["flagged"],
                             "suspected_failure": r["suspected_failure"], "f": round(r["f_gui"], 3), "baseline_source": rep[r["obj"]].get("source")})
            unv = [o for o in objs if o["status"] == "unverified"]
            s = DS_SETTINGS[t["ds"]]
            return {"tile_id": tile_id, "pool": self.pool, "ds": t["ds"], "gsd_m": s["gsd_m"], "partition": t.get("partition"),
                    "source_image": t.get("source_image"), "n": len(objs), "verified": len(objs) - len(unv),
                    "recovery_deficit": round(sum(o["f"] for o in unv), 3), "readonly": self.readonly, "objects": objs,
                    "work_order": [o["obj"] for o in sorted(unv, key=lambda o: (-o["f"], o["obj"]))]}

    def tile_repair_all(self, tile_id, only_flagged=False):
        """Generate the policy's first repair candidate for every unverified object of the tile (lazy SAM)."""
        with self.lock:
            t0 = time.time(); n = 0
            for i in range(len(self.tiles[tile_id]["points"])):
                st = self.state["objects"].get(self.oid(tile_id, i), {})
                if st.get("status", "unverified") != "unverified" or st.get("candidate"):
                    continue
                if only_flagged and not st.get("flagged", True):
                    continue
                self._ensure(tile_id, i); n += 1
            self.log({"event": "tile_repair_all", "tile": tile_id, "generated": n, "s": round(time.time() - t0, 2)})
            return {"generated": n, "runtime_s": round(time.time() - t0, 2), "tile": self.tile_view(tile_id)}

    def tile_batch(self, tile_id, objs, decision, active_ms=0):
        """Batch human decision over several objects of one tile (approve_repair / keep_original / quarantine)."""
        assert decision in ("approve_repair", "keep_original", "quarantine"), decision
        done = []
        for i in objs:
            st = self.state["objects"].get(self.oid(tile_id, int(i)), {})
            if st.get("status", "unverified") != "unverified":
                continue
            if decision == "approve_repair" and not st.get("candidate"):
                continue
            self.feedback(tile_id, int(i), decision, None, None, {"batch": True}, "tile batch", active_ms / max(1, len(objs)))
            done.append(int(i))
        return {"applied": done, "tile": self.tile_view(tile_id)}
