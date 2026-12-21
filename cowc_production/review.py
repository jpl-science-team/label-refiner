#!/usr/bin/env python3
"""Production-only RECLAIM v3 reviewer and audited export; no model updates."""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import secrets
import threading
import time
import uuid
from pathlib import Path

from campaign import BUCKET, PROD_PARTITION, load_run, sha, verify_inputs

QUEUE_ORDER = {"previously_rejected": 0, "missing_baseline": 1,
               "incomplete_baseline": 2, "baseline_available": 3}


def valid_obb(obb):
    if obb is None or len(obb) != 5 or not all(math.isfinite(float(x)) for x in obb):
        raise ValueError("Expected five finite OBB parameters [cx,cy,L,W,theta].")
    if min(float(obb[2]), float(obb[3])) <= 0:
        raise ValueError("Nonpositive OBB dimensions.")
    return list(map(float, obb))


def corners(obb, w, h):
    cx, cy, L, W, th = valid_obb(obb)
    c, s = math.cos(th), math.sin(th)
    return [( (cx + x*c - y*s)/w, (cy + x*s + y*c)/h)
            for x,y in [(-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2)]]


@contextlib.contextmanager
def exclusive(dest):
    p = dest / "review.lock"
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"{p} exists; stop the other reviewer/exporter first. Only remove a stale lock after verifying no reviewer is running.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        yield
    finally:
        p.unlink(missing_ok=True)


class ProductionScope:
    """Separate production allocation; never mutates/overrides partitions.py."""
    def __init__(self, manifest, digest):
        self.sha256 = digest
        self.short = digest[:12]
        self.version = manifest["schema"]
        self.tiles = {t["name"]: t for t in manifest["tiles"]}
        if len(self.tiles) != len(manifest["tiles"]):
            raise ValueError("Duplicate name in production manifest")

    def check_session_tile(self, bucket, name, source_image, claimed_partition=None, strict_allocation=True):
        if bucket != BUCKET or name not in self.tiles or self.tiles[name]["source_image"] != source_image:
            raise PermissionError("Tile does not belong to this production allocation")
        if claimed_partition not in (None, PROD_PARTITION):
            raise PermissionError("Not a production partition")
        return PROD_PARTITION

    def is_quarantined(self, rec):
        return False  # no experimental logs are loaded in this separate campaign

    def banner(self, bucket):
        if bucket != BUCKET:
            raise PermissionError("Not a production bucket")
        return dict(manifest="production manifest.json", manifest_version=self.version,
                    sha256=self.sha256, sha256_short=self.short, canonical_partition=PROD_PARTITION,
                    allowed_source_mosaics=sorted({t["source_image"] for t in self.tiles.values()}),
                    policy_training=False, formal_analysis=False)


def make_agent(dest, manifest, digest, device, annotator, load_models=True):
    """Use the pinned upstream inference and review implementation, with local state only."""
    from agent.core_v3 import AgentV3, FeedbackLog, NeuralRankerV3, FeatureMatchedLogistic, PolicyLeakError, DS

    class ProductionAgent(AgentV3):
        def __init__(self):
            self.canon = ProductionScope(manifest, digest)
            self.bucket, self.session_mode, self.round_id = BUCKET, "production_review", manifest["run"]
            self.pass_id, self.annotator = "p1", annotator
            self.blinded = self.conventional = False
            self.protocol_arm = "standard"
            self.arm_half = self.session_order_index = None
            self.excluded_protocol_arm_tiles = 0
            self.data_source = "production_only"
            self.tiles = {t["tile_id"]: dict(t, objects=[dict(o) for o in t["objects"]]) for t in manifest["tiles"]}
            self.workdir = dest
            self.use_sam = True
            self.lock = threading.RLock()
            self.compute_lock = threading.RLock()
            self.mutation_lock = threading.RLock()
            self._imgs, self._grads, self._sam, self._adapters = {}, {}, None, {}
            self.cands, self.fcache = {}, {}
            self.session_id = uuid.uuid4().hex[:12]
            self._sam_load_ms = 0.0
            self._sam_loaded_once = False
            self._bg_compute_ms = 0.0
            self._cand_compute_meta = {}
            # A fresh cache for each device. All other code/inputs/policy are fixed per run.
            self.cache_dir = dest / "cache" / device
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.log = FeedbackLog(dest / "decisions.jsonl")
            self.policy_dir = dest / "policy"
            self.policy_sha256 = {k:manifest["policy_hashes"][k] for k in ("neural","logistic")}
            self.frozen_policy_sha256 = self.policy_sha256["neural"]
            version = manifest["policy_version"]
            np_ = self.policy_dir / f"{version}_neural.pt"
            lp = self.policy_dir / f"{version}_logistic.json"
            if sha(np_) != self.policy_sha256["neural"] or sha(lp) != self.policy_sha256["logistic"]:
                raise ValueError("Production policy snapshot integrity mismatch.")
            if load_models:
                self.neural = NeuralRankerV3.load(np_)
                self.logistic = FeatureMatchedLogistic.load(lp)
                if self.neural.version != version or self.neural.has_quality_head:
                    raise ValueError("Unexpected production ranker")
            self._replay()
            self._prefetch_thread = None
            # Upstream replay doesn't expire a completion after revisions, so reconstruct it here.
            self.complete.clear()
            for r in self.log.records:
                if r["decision"] == "complete_tile":
                    self.complete.add(r["tile_id"])
                elif r["kind"] == "object" or r["decision"] == "add_missing":
                    self.complete.discard(r["tile_id"])

        def _check_replay_record(self, r):
            super()._check_replay_record(r)
            if r.get("trainable") or r.get("data_source") != "production_only":
                raise PermissionError("Non-production/trainable record in isolated log.")
            if r.get("frozen_policy_sha256") != self.frozen_policy_sha256:
                raise ValueError("Production decision policy mismatch.")

        def _base_rec(self, tid, kind, decision, timing):
            r = super()._base_rec(tid, kind, decision, timing)
            t = self.tiles[tid]
            r.update(trainable=False, production_only=True, research_partition=t["research_partition"],
                     original_split=t["split"], queue=t["queue"])
            return r

        def adapter(self, ds):
            if ds not in self._adapters:
                from agent.tools.segmentation import SamBackend, LabelRefinerAdapter
                if self._sam is None:
                    t0 = time.perf_counter()
                    self._sam = SamBackend(ckpt=manifest["sam_checkpoint"], device=device, color="rgb")
                    self._sam_load_ms = (time.perf_counter()-t0)*1000
                    self._sam_loaded_once = True
                s = DS[ds]
                self._adapters[ds] = LabelRefinerAdapter(self._sam,s["lr_car"],s["box_half"],s["cop"])
            return self._adapters[ds]

        def img(self, tid):
            with self.lock:
                im = super().img(tid)
                while len(self._imgs) > 12:
                    k = next(k for k in self._imgs if k != tid)
                    self._imgs.pop(k,None)
                return im

        def _object_features(self, tid, i, actions):
            result = super()._object_features(tid, i, actions)
            while len(self._grads) > 8:
                self._grads.pop(next(k for k in self._grads if k != tid))
            return result

        def _candidates_compute(self, tid, i, key, is_background=False):
            result = super()._candidates_compute(tid,i,key,is_background)
            with self.lock:
                while len(self.cands) > 256:
                    self.cands.pop(next(k for k in self.cands if k != key))
            return result

        def tiles_ranked(self, order="tile_completion"):
            d = super().tiles_ranked(order)
            for row in d["tiles"]:
                t = self.tiles[row["tile_id"]]
                row["queue"] = t["queue"]
                row["research_partition"] = t["research_partition"]
                row["name"] = f"[{t['queue']}] {t['name']}"
            # Explicitly rejected first, then absent/incomplete B0, then all other tiles.
            d["tiles"].sort(key=lambda row:(row["complete"], QUEUE_ORDER[row["queue"]]))
            for i,row in enumerate(d["tiles"],1):
                row["rank"] = i
            return d

        def decide(self, tid, i, decision, obb=None, action=None, timing=None, note=""):
            with self.mutation_lock:
                if decision == "manual_correction":
                    valid_obb(obb)
                if decision == "keep_original":
                    valid_obb(self.tiles[tid]["objects"][i]["original_obb"])
                    if self.tiles[tid]["objects"][i]["baseline_source"] == "lr_dropped_placeholder":
                        raise ValueError("This is a placeholder, not an actual original OBB. Approve a valid repair or manually correct.")
                if decision == "approve_candidate":
                    c = self.candidates(tid,i)
                    a = action or c["proposed_action"]
                    if a not in c["actions"] or not c["ok"][c["actions"].index(a)]:
                        raise ValueError("Cannot approve a failed candidate. Select another or manually correct.")
                    valid_obb(c["obbs"][c["actions"].index(a)])
                    if a == "keep_original" and self.tiles[tid]["objects"][i]["baseline_source"] == "lr_dropped_placeholder":
                        raise ValueError("Cannot approve a keep-original placeholder.")
                r = super().decide(tid,i,decision,obb,action,timing,note)
                self.complete.discard(tid)
                r["tile"] = self.tile_view(tid)
                return r

        def add_missing(self, tid, obb, timing=None,note=""):
            with self.mutation_lock:
                valid_obb(obb)
                r = super().add_missing(tid,obb,timing,note)
                self.complete.discard(tid)
                r["tile"] = self.tile_view(tid)
                return r

        def complete_tile(self, tid, timing=None,allow_point_free=False):
            with self.mutation_lock:
                for i in self.visible_objects(tid):
                    r = self.status.get((tid,i))
                    if r is None or r["decision"] == "quarantine":
                        raise ValueError("Resolve all original, missing, and quarantined vehicles before completion.")
                    if r["decision"] not in ("mark_duplicate","not_vehicle"):
                        valid_obb(r.get("final_obb"))
                return super().complete_tile(tid,timing,False)

        def policy_update(self, note=""):
            raise PolicyLeakError("Production annotation never trains or changes a policy.")

    return ProductionAgent()


def export(dest, manifest, digest, partial):
    # Loading/replay only: do not load SAM or a neural checkpoint for export.
    a = make_agent(dest, manifest, digest, "cpu", "production", load_models=False)
    if not partial and len(a.complete) != len(a.tiles):
        raise RuntimeError("Not all tiles completed. Finish review or explicitly request --partial.")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = dest/"exports"/stamp
    labels = out/"labels"; labels.mkdir(parents=True)
    records, out_of_bounds = [], []
    queue_stats = {k: {"tiles": 0, "complete_tiles": 0, "original_points": 0,
                       "decisions": {}, "top_candidate_approvals": 0, "alternate_approvals": 0}
                   for k in QUEUE_ORDER}
    for t in a.tiles.values():
        q = queue_stats[t["queue"]]
        q["tiles"] += 1
        q["original_points"] += t["n_dots"]
        q["complete_tiles"] += int(t["tile_id"] in a.complete)
        for i in a.visible_objects(t["tile_id"]):
            r = a.status.get((t["tile_id"],i))
            if r is None: continue
            d = r["decision"]
            q["decisions"][d] = q["decisions"].get(d,0) + 1
            if d == "approve_candidate":
                q["top_candidate_approvals" if r.get("approved_was_proposed") else "alternate_approvals"] += 1
    for q in queue_stats.values():
        q["human_active_ms_all_interactions"] = 0.0
        q["wall_elapsed_ms_all_interactions"] = 0.0
    for r in a.log.records:
        q = queue_stats[a.tiles[r["tile_id"]]["queue"]]
        timing = r.get("timing",{})
        q["human_active_ms_all_interactions"] += timing.get("human_active_ms",0)
        q["wall_elapsed_ms_all_interactions"] += timing.get("wall_elapsed_ms",0)
    for tid in sorted(a.complete):
        t = a.tiles[tid]
        rows, reviewed = [], []
        for i in a.visible_objects(tid):
            r = a.status.get((tid,i))
            if r is None or r["decision"] == "quarantine":
                raise ValueError(f"Unresolved object in completed tile {tid}#{i}")
            item = dict(obj=i, point=t["objects"][i]["point"], point_source=t["objects"][i]["point_source"],
                        dot_index=t["objects"][i].get("dot_index"), decision=r["decision"], log_seq=r["seq"],
                        obb=r.get("final_obb"), approved_action=r.get("approved_action"))
            if r["decision"] not in ("mark_duplicate","not_vehicle"):
                pt = corners(r["final_obb"],t["w"],t["h"])
                item["normalized_corners"] = pt
                if any(not 0<=x<=1 for p in pt for x in p):
                    out_of_bounds.append(f"{tid}#{i}")
                rows.append("0 "+" ".join(f"{x:.8f}" for p in pt for x in p))
            reviewed.append(item)
        (labels/(t["name"]+".txt")).write_text("\n".join(rows)+("\n" if rows else ""),encoding="utf-8")
        records.append(dict(tile_id=tid, name=t["name"], source_image=t["source_image"], split=t["split"],
                            research_partition=t["research_partition"], queue=t["queue"],
                            img=t["img"], patch=t["patch"], objects=reviewed))
    result=dict(manifest_sha256=digest, log_sha256=sha(a.log.path) if a.log.path.exists() else None,
                policy_sha256=a.frozen_policy_sha256, completed_tiles=len(records), total_tiles=len(a.tiles),
                unresolved_tiles=len(a.tiles)-len(records), partial=partial,
                geometry="Unclipped normalized corners; out-of-bounds rows are flagged, not silently changed.",
                out_of_bounds=out_of_bounds, queue_stats=queue_stats, tiles=records)
    (out/"reviewed_annotations.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"Exported {len(records)}/{len(a.tiles)} completed tiles to {out}; {len(out_of_bounds)} boundary OBBs flagged.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["serve","export"])
    p.add_argument("--run", required=True)
    p.add_argument("--port", type=int, default=8811)
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    p.add_argument("--annotator", default="bridgit")
    p.add_argument("--partial", action="store_true")
    args=p.parse_args()
    if args.device=="cpu":
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    dest,m,digest=load_run(args.run)
    with exclusive(dest):
        verify_inputs(m)
        if args.command=="export":
            export(dest,m,digest,args.partial)
            return
        if sha(m["sam_checkpoint"])!=m["sam_sha256"]:
            raise ValueError("SAM checkpoint changed.")
        from gui.server_v3 import make_handler_v3
        from http.server import ThreadingHTTPServer
        a=make_agent(dest,m,digest,args.device,args.annotator)
        token=secrets.token_urlsafe(24)
        with ThreadingHTTPServer(("127.0.0.1",args.port),make_handler_v3(a,token)) as server:
            print(f"COWC production only: {m['split']} / {m['policy_version']} / {args.device}",flush=True)
            print(f"Completed {len(a.complete)}/{len(a.tiles)}. Policy updates disabled.",flush=True)
            print(f"http://127.0.0.1:{args.port}/?token={token}",flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__=="__main__":
    main()
