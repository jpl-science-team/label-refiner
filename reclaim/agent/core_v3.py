"""RECLAIM v3 agent: the integrated, scientifically controlled human-verification system.

* Data: tiles come from the FROZEN single-campaign allocation (manifests/cowc_v3_staged_manifest.json for COWC,
  manifests/reclaim_v3_freeze.json for the small EAGLE subsets). Original COWC dots are preserved verbatim and tagged
  point_source='cowc_dot' (EAGLE: 'eagle_box_center'; Label Refiner boxes without a dot: 'lr_obb_center';
  human-added missing vehicles: 'human_added').
* Proposals: for every vehicle all 12 repair procedures are executed, the EVALUATED candidate-specific diagnostics
  (agent/diagnosis/candidate_diagnostics.py) are computed for every candidate, and candidates are ranked by the active
  NeuralRankerV3 (no auxiliary quality head). The feature-matched logistic model and the stateless diagnostic score
  are computed and logged alongside. Nothing is ever accepted automatically (AUTO_ACCEPT_ENABLED is False).
* Acquisition: tile completion is the default (agent/verification/acquisition_v3); the others stay selectable.
* Session modes (frozen per bucket, see BUCKET_MODES): blinded reference buckets (Utah + held-out dev mosaics +
  EAGLE agreement subset + IAA repeat) NEVER expose candidates, Label Refiner boxes, rankings or f.
* Log: one append-only, hash-chained JSONL per (bucket, round, pass); the session state is REPLAYED from it, so
  every manual annotation is collected once and can be replayed for every later evaluation / ablation.
* Policy updates use ONLY trainable records (bucket cowc_feedback_pool, mode dev_feedback, partition
  cowc_dev_feedback); anything else raises PolicyLeakError.
* v3.1 partition lock ([t655u]): every tile, record, replay, cache and policy update is checked against the ONE canonical
  manifest (partitions.py / manifests/canonical_partitions.json). Partitions are resolved per SOURCE MOSAIC (never per
  city), unknown / conflicting assignments fail closed, there is no staged-manifest override, and quarantined records
  are preserved but never replayed or trained on.
"""
import glob, hashlib, json, math, os, pickle, threading, time, uuid
from pathlib import Path
import cv2
import numpy as np
from reclaim_io import canon
from evaluation.metrics import poly_iou
from agent.tools.library import ACTIONS, Context, run_action
from agent.diagnosis.descriptors import diagnose, descriptor_vector
from agent.diagnosis.candidate_diagnostics import candidate_diagnostics, TileGradients, stateless_diagnostic_scores, DIAG_NAMES
from agent.policy.neural_ranker_v3 import NeuralRankerV3, FeatureMatchedLogistic, features_v3, AUTO_ACCEPT_ENABLED
from agent.verification import acquisition_v3 as ACQ
from agent.learning import supervision_v3 as SUP
import partitions as PART

ROOT = Path(__file__).resolve().parents[1]
ACTION_LIST = list(ACTIONS)
DS = {"cowc15": dict(gsd_m=0.15, lr_car=30, box_half=None, cop=False), "eagle25": dict(gsd_m=0.25, lr_car=21, box_half=7, cop=True)}
BUCKET_MODES = {
    "pilot_usability": "pilot",
    "cowc_feedback_pool": "dev_feedback",
    "cowc_reference_utah": "blinded_reference",
    "cowc_reference_within_domain": "blinded_reference",
    "iaa_repeat": "blinded_reference",
    "eagle_human_verification": "eagle_verification",
    "eagle_blinded_agreement": "blinded_reference",
}
SESSION_MODES = ("pilot", "dev_feedback", "blinded_reference", "eagle_verification", "eval_audit")
BLINDED_MODES = ("blinded_reference",)
DEV_DECISIONS = ("approve_candidate", "keep_original", "manual_correction", "mark_duplicate", "not_vehicle", "quarantine")
BINARY_ARM_DECISIONS = ("approve_candidate", "keep_original", "reject_candidate", "mark_duplicate", "not_vehicle", "quarantine")
CONVENTIONAL_ARM_DECISIONS = ("keep_original", "manual_correction", "mark_duplicate", "not_vehicle", "quarantine")
PROTOCOL_ARMS = ("standard", "binary_verification", "complete_correction", "conventional_inspection")
REF_DECISIONS = ("reference_obb", "mark_duplicate", "not_vehicle", "uncertain")
TILE_DECISIONS = ("add_missing", "add_independent_ref", "complete_tile")
RENAMED_BUCKETS = {"cowc_reference_heldout_dev_mosaics": "cowc_reference_within_domain"}


def classify_baseline_provenance(obj):
    """Strictly separate unmodified VS Label Refiner outputs, reconstructed placeholders, and RECLAIM bug-fixed outputs."""
    bs = (obj or {}).get("baseline_source") or ""
    if bs in ("lr_matched", "lr_unmatched_obb", "sam", "corrected"):
        return "raw_vs_lr"
    if bs in ("lr_dropped_placeholder", "fallback"):
        return "reconstructed_placeholder"
    return "reclaim_bugfixed"


def load_protocol_arms():
    """Load and hash-verify the disjoint 3-arm timing comparison manifest (v3.2)."""
    mp = ROOT / "manifests/protocol_arms_v3_2.json"
    sp = ROOT / "manifests/protocol_arms_v3_2.sha256"
    want = sp.read_text().strip().split()[0]
    if PART.sha256_file(mp) != want:
        raise PART.PartitionError("protocol_arms_v3_2.json hash mismatch")
    doc = json.loads(mp.read_text())
    canon = PART.load_canonical()
    if doc.get("canonical_manifest_sha256") != canon.sha256:
        raise PART.PartitionError("protocol_arms_v3_2.json canonical hash does not match active canonical_partitions.json")
    return doc


class PolicyLeakError(RuntimeError):
    pass


class BlindedViolation(PermissionError):
    pass


SCHEMA_VERSION = "v3.3"

def brightness_bin(img):
    g = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    return ("dark(<85)" if g < 85 else ("bright(>170)" if g > 170 else "normal(85-170)")), round(g, 1)


def image_condition_descriptors(img):
    """Compute imaging-condition stratifications: grayscale/color, brightness, contrast."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    mean_g = float(gray.mean())
    std_g = float(gray.std())
    b_bin = "dark(<85)" if mean_g < 85 else ("bright(>170)" if mean_g > 170 else "normal(85-170)")
    c_bin = "low(<30)" if std_g < 30 else ("high(>60)" if std_g > 60 else "normal(30-60)")
    if img.ndim == 3 and img.shape[2] >= 3:
        diff = np.abs(img[:, :, 0].astype(np.int16) - img[:, :, 1].astype(np.int16)).mean() +                np.abs(img[:, :, 1].astype(np.int16) - img[:, :, 2].astype(np.int16)).mean()
        color_mode = "grayscale" if diff < 2.0 else "color"
    else:
        color_mode = "grayscale"
    return {
        "color_mode": color_mode,
        "brightness_bin": b_bin,
        "mean_gray": round(mean_g, 2),
        "contrast_bin": c_bin,
        "std_gray": round(std_g, 2),
    }


def classify_supervision_provenance(decision):
    """Distinguish independent human geometric corrections from approved candidates and retained originals.
    Never describes approvals as independent geometric ground truth."""
    if decision == "manual_correction":
        return "independent_human_geometric_correction"
    if decision == "approve_candidate":
        return "approved_candidate_geometry"
    if decision == "keep_original":
        return "retained_original_geometry"
    return "non_ranking"


def collect_cumulative_dev_records(logdir, *, validate_integrity=True):
    """Shared cumulative feedback loader used by BOTH operational AgentV3.policy_update() and offline eval_human_rounds.load_dev().

    Scans ALL authorized logs/v3/cowc_feedback_pool/*.jsonl files, verifies hash-chain & canonical partition
    integrity, skips quarantined/pilot/reference/iaa_repeat/conventional_inspection/binary_verification records,
    retains ONLY the latest valid supervision state per (tile_id, obj), and preserves ALL historical interaction
    costs across revisions and rounds.
    """
    from evaluation.log_integrity import validate_log_file
    canon = PART.load_canonical()
    log_paths = sorted(glob.glob(str(Path(logdir) / "cowc_feedback_pool" / "*.jsonl")))
    all_recs = []
    source_files = []
    for p in log_paths:
        if validate_integrity:
            try:
                recs, _ = validate_log_file(p, expected_bucket="cowc_feedback_pool", allow_legacy_replay=True)
            except PART.PartitionViolation as e:
                raise PolicyLeakError(str(e)) from e
        else:
            recs = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
        if recs:
            source_files.append(str(p))
        for r in recs:
            r_copy = dict(r)
            r_copy["_source_log"] = str(p)
            all_recs.append(r_copy)

    # Sort deterministically across rounds by (ts, _source_log, seq) so later rounds cleanly supersede earlier rounds
    all_recs.sort(key=lambda r: (r.get("ts", ""), r.get("_source_log", ""), int(r.get("seq", 0))))

    latest_by_obj = {}
    cost_by_obj = {}
    for r in all_recs:
        if canon.is_quarantined(r):
            continue
        if r.get("kind") != "object":
            continue
        if r.get("protocol_arm", "standard") in ("conventional_inspection", "binary_verification"):
            continue
        key = (r["tile_id"], r["obj"])
        t = r.get("timing") or {}
        act = float(t.get("human_active_ms", t.get("active_ms", 0.0)))
        cost_by_obj[key] = cost_by_obj.get(key, 0.0) + max(0.0, act)
        latest_by_obj[key] = r

    dev = []
    for key, r in sorted(latest_by_obj.items(), key=lambda kv: (kv[1].get("ts", ""), kv[1].get("_source_log", ""), int(kv[1].get("seq", 0)))):
        if r.get("decision") in SUP.RANKING_DECISIONS:
            assert_trainable(r)
            rec_out = dict(r)
            rec_out["supervision_provenance"] = classify_supervision_provenance(r["decision"])
            rec_out["cumulative_obj_active_ms"] = cost_by_obj.get(key, 0.0)
            dev.append(rec_out)

    meta = {
        "source_log_files": source_files,
        "n_trainable_objects": len(dev),
        "cumulative_interaction_cost_ms": sum(cost_by_obj.values()),
        "supervision_counts": {
            "manual_correction": sum(1 for r in dev if r["decision"] == "manual_correction"),
            "approve_candidate": sum(1 for r in dev if r["decision"] == "approve_candidate"),
            "keep_original": sum(1 for r in dev if r["decision"] == "keep_original"),
        },
    }
    return dev, meta


def _canonical_reason(rec):
    try:
        PART.load_canonical().assert_policy_trainable(rec)
        return None
    except PART.PartitionError as e:
        return f"{type(e).__name__}: {e}"


def is_trainable(rec):
    return (rec.get("bucket") == "cowc_feedback_pool" and rec.get("session_mode") == "dev_feedback"
            and rec.get("protocol_arm", "standard") not in ("conventional_inspection", "binary_verification")
            and rec.get("partition") == "cowc_dev_feedback" and rec.get("decision") in SUP.RANKING_DECISIONS
            and _canonical_reason(rec) is None)


def assert_trainable(rec):
    if not is_trainable(rec):
        why = _canonical_reason(rec)
        raise PolicyLeakError(f"record seq={rec.get('seq')} bucket={rec.get('bucket')} mode={rec.get('session_mode')} "
                              f"partition={rec.get('partition')} decision={rec.get('decision')} must never update the evaluated policy"
                              + (f" [{why}]" if why else ""))


class FeedbackLog:
    """Append-only, hash-chained JSONL. Records are never rewritten; a changed decision is a new record that
    'supersedes' an earlier seq."""
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.records.append(json.loads(line))
        self.verify()

    def verify(self):
        prev = "genesis"
        for r in self.records:
            body = {k: v for k, v in r.items() if k != "hash"}
            if r.get("prev_hash") != prev or r.get("hash") != hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest():
                raise RuntimeError(f"feedback log {self.path} hash chain broken at seq {r.get('seq')}")
            prev = r["hash"]
        return True

    def append(self, rec):
        rec = dict(rec, seq=len(self.records), prev_hash=self.records[-1]["hash"] if self.records else "genesis")
        rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
        self.records.append(rec)
        return rec


def load_freeze():
    p = ROOT / "manifests/reclaim_v3_freeze.json"
    return json.loads(p.read_text()) if p.exists() else {}


def frozen_init_artifact_sha():
    return load_freeze()["initial_policy"]["artifacts"]


class AgentV3:
    def __init__(self, bucket, round_id="R1", staged_manifest=None, workdir=None, use_sam=True, annotator="bridgit",
                 pass_id=None, session_mode=None, eagle_tiles=None, tiles=None, policy_dir=None, prefetch=False,
                 protocol_arm="standard", arm_half=None):
        if bucket in RENAMED_BUCKETS:
            raise ValueError(f"bucket {bucket} was renamed to {RENAMED_BUCKETS[bucket]} in the v3.1 partition lock")
        if bucket not in BUCKET_MODES:
            raise ValueError(f"bucket must be one of {sorted(BUCKET_MODES)}")
        if protocol_arm not in PROTOCOL_ARMS:
            raise ValueError(f"protocol_arm must be one of {PROTOCOL_ARMS}")
        if arm_half is not None:
            if protocol_arm == "standard":
                raise ValueError("arm_half is only valid when protocol_arm != 'standard'")
            if arm_half not in (1, 2):
                raise ValueError("arm_half must be 1 or 2")
        self.canon = PART.load_canonical()            # verified (sidecar + pinned hash + referenced manifests) or raises
        if self.canon.bucket(bucket)["mode"] != BUCKET_MODES[bucket]:
            raise PART.PartitionError(f"bucket {bucket}: code mode {BUCKET_MODES[bucket]} != canonical mode {self.canon.bucket(bucket)['mode']}")
        if staged_manifest is not None:
            raise PART.PartitionError("--staged-manifest overrides are disabled: tiles come only from the canonical partition manifest")
        forced = BUCKET_MODES[bucket]
        if session_mode is not None and session_mode != forced and not (session_mode == "eval_audit" and forced != "blinded_reference"):
            raise BlindedViolation(f"bucket {bucket} is frozen to session mode {forced} (got {session_mode})")
        self.bucket, self.session_mode, self.round_id = bucket, session_mode or forced, round_id
        self.blinded = self.session_mode in BLINDED_MODES
        if protocol_arm != "standard" and (self.blinded or bucket not in ("cowc_feedback_pool", "pilot_usability")):
            raise BlindedViolation(f"protocol_arm={protocol_arm} is only allowed on cowc_feedback_pool / pilot_usability (got {bucket})")
        self.protocol_arm = protocol_arm
        self.arm_half = arm_half
        self.session_order_index = None
        self.excluded_protocol_arm_tiles = 0
        self.conventional = (protocol_arm == "conventional_inspection")
        self.pass_id = pass_id or ("iaa_repeat" if bucket == "iaa_repeat" else "p1")
        if bucket == "iaa_repeat" and self.pass_id == "p1":
            raise ValueError("iaa_repeat must never use pass_id='p1' (isolated from original pass-1 reference annotations)")
        self.annotator = annotator
        self.workdir = Path(workdir or ROOT)
        self.use_sam = use_sam
        self.lock = threading.RLock()
        self.compute_lock = threading.RLock()   # serializes SAM / candidate computation without blocking GUI reads
        if eagle_tiles is not None:
            raise PART.PartitionError("eagle_tiles overrides are disabled: EAGLE tiles come only from the canonical partition manifest")
        if tiles is not None:
            # programmatic tiles (tests / harnesses only; the CLI never passes them): still validated per source mosaic
            self.data_source = "injected"
            for t in tiles.values():
                t["partition"] = self.canon.check_session_tile(bucket, t["name"], t["source_image"], claimed_partition=t.get("partition"),
                                                               strict_allocation=False)
            self.tiles = tiles
        else:
            self.data_source = "canonical_allocation"
            self.tiles = self._load_tiles(bucket)
            if bucket == "cowc_feedback_pool":
                arms_doc = load_protocol_arms()
                all_arm_names = {n for a in arms_doc["arms"].values() for n in a["tiles"]}
                if protocol_arm == "standard":
                    # Automatically exclude the 18 randomized protocol-arm tiles so the main feedback session
                    # never unintentionally asks the annotator to re-annotate them (leaving 77 non-overlapping tiles).
                    before = len(self.tiles)
                    self.tiles = {tid: t for tid, t in self.tiles.items() if t["name"] not in all_arm_names}
                    self.excluded_protocol_arm_tiles = before - len(self.tiles)
                else:
                    if arm_half in (1, 2):
                        want_names = set(arms_doc["arms"][protocol_arm][f"half_{arm_half}_tiles"])
                        sched = [s for s in arms_doc["counterbalancing"]["schedule"] if s["arm"] == protocol_arm and s["half"] == arm_half]
                        self.session_order_index = sched[0]["session_order_index"] if sched else None
                    else:
                        want_names = set(arms_doc["arms"][protocol_arm]["tiles"])
                    self.tiles = {tid: t for tid, t in self.tiles.items() if t["name"] in want_names}
                    if len(self.tiles) != len(want_names):
                        raise PART.PartitionError(f"protocol_arm {protocol_arm}: expected {len(want_names)} tiles, loaded {len(self.tiles)}")
        for t in self.tiles.values():
            t.setdefault("bucket", bucket)
        self._imgs, self._grads, self._sam, self._adapters = {}, {}, None, {}
        self.cands, self.fcache = {}, {}
        self.session_id = uuid.uuid4().hex[:12]
        self._sam_load_ms = 0.0
        self._sam_loaded_once = False
        self._bg_compute_ms = 0.0
        self._cand_compute_meta = {}
        # feature / candidate cache segregated per bucket (= per partition); blinded sessions never create or write cache files
        self.cache_dir = self.workdir / "gui/session/v3_cache" / bucket
        if not self.blinded and not self.conventional:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.workdir / "logs/v3" / bucket / f"{round_id}__{self.pass_id}.jsonl"
        if bucket == "iaa_repeat" and log_path.parent.name != "iaa_repeat":
            raise PART.PartitionError("iaa_repeat log must live strictly under logs/v3/iaa_repeat/")
        self.log = FeedbackLog(log_path)
        self.policy_dir = Path(policy_dir or (self.workdir / "agent/policy/v3_versions"))
        self.neural, self.logistic = self._load_policy()
        self._replay()
        self._prefetch_thread = None
        if prefetch and not self.blinded and not self.conventional:
            self.start_prefetch()

    # ------------------------------------------------------------------ data
    def _load_tiles(self, bucket):
        cb = self.canon.bucket(bucket)
        if bucket.startswith("eagle_"):
            tiles = self._load_eagle(cb["tiles"])
            if sorted(tiles) != sorted(cb["tiles"]):
                raise PART.PartitionError(f"{bucket}: loaded EAGLE tiles differ from the canonical tile list")
            for t in tiles.values():
                t["partition"] = self.canon.check_session_tile(bucket, t["tile_id"], t["source_image"])
            return tiles
        rel = "manifests/cowc_v3_staged_manifest.json"
        mp = ROOT / rel
        if PART.sha256_file(mp) != self.canon.data["referenced_manifests"][rel]:
            raise PART.PartitionError(f"{rel} does not match the hash pinned in the canonical partition manifest")
        man = json.loads(mp.read_text())
        names = cb["tiles"]
        if sorted(man["allocation"][cb["staged_allocation_key"]]) != sorted(names):
            raise PART.PartitionError(f"{bucket}: staged allocation differs from the canonical tile list")
        tiles = {}
        for n in names:
            t = man["allocated_tiles"][n]
            PART.assert_not_sealed(t["img"])
            if t["name"] != n:
                raise PART.PartitionError(f"staged manifest entry {n} names tile {t['name']}")
            part = self.canon.check_session_tile(bucket, n, t["mosaic"])
            tid = "cowc15__" + n
            tiles[tid] = {"tile_id": tid, "name": n, "ds": "cowc15", "img": t["img"], "w": t["w"], "h": t["h"], "city": t["city"],
                          "source_image": t["mosaic"], "partition": part, "density_bin": t["density_bin"],
                          "objects": [dict(o) for o in t["objects"]], "reference": None}
        return tiles

    def _load_eagle(self, tile_ids):
        import csv
        from reclaim_io import load_pool_tiles
        from agent.tools.segmentation import yolo8_to_obb
        want = set(tile_ids); tiles = {}
        for t in load_pool_tiles(("eagle25",)):
            if t["tile_id"] not in want:
                continue
            d = ROOT / "datasets/baseline/label_refiner_outputs/eagle25"
            lines = [l for l in (d / "labels" / f"{t['tile_id']}.txt").read_text().split("\n") if l.strip()]
            base = [yolo8_to_obb([float(v) for v in l.split()[1:9]], t["size"], t["size"]) for l in lines]
            rep = sorted([r for r in csv.DictReader(open(d / "refinement_report.csv")) if r["image"] == t["tile_id"] + ".png"], key=lambda r: int(r["box"]))
            objs = [{"point": list(p), "point_source": "eagle_box_center", "original_obb": [float(v) for v in b],
                     "baseline_source": rep[k]["source"] if k < len(rep) else "sam"} for k, (p, b) in enumerate(zip(t["points"], base))]
            tiles[t["tile_id"]] = {"tile_id": t["tile_id"], "name": t["tile_id"], "ds": "eagle25", "img": t["img"], "w": t["size"], "h": t["size"],
                                   "city": "EAGLE", "source_image": t["source_image"], "partition": "eagle_authorized_dev",
                                   "density_bin": "n/a", "objects": objs, "reference": t.get("gt")}   # expert OBBs: never sent to the GUI
        return tiles

    def img(self, tid):
        if tid not in self._imgs:
            im = cv2.imread(self.tiles[tid]["img"])
            if im is None:
                raise FileNotFoundError(self.tiles[tid]["img"])
            self._imgs[tid] = im
            t = self.tiles[tid]
            t["brightness_bin"], t["mean_gray"] = brightness_bin(im)
        return self._imgs[tid]

    def condition(self, tid):
        t = self.tiles[tid]
        if "brightness_bin" not in t:
            self.img(tid)
        return f"{t['city']}|{t['brightness_bin']}|{t['density_bin']}"

    def adapter(self, ds):
        if not self.use_sam:
            return None
        if ds not in self._adapters:
            from agent.tools.segmentation import SamBackend, LabelRefinerAdapter
            if self._sam is None:
                t_sam0 = time.perf_counter()
                self._sam = SamBackend(color="rgb")
                self._sam_load_ms = round((time.perf_counter() - t_sam0) * 1000.0, 2)
                self._sam_loaded_once = True
            s = DS[ds]
            self._adapters[ds] = LabelRefinerAdapter(self._sam, s["lr_car"], s["box_half"], s["cop"])
        return self._adapters[ds]

    def oid(self, tid, i):
        return f"{tid}#{i}"

    # ------------------------------------------------------------------ policy
    def _load_policy(self):
        """Load the evaluated ranker and VERIFY it: v3_init must match the frozen artifact hashes; a v3_rN update must
        match the hashes in its immutable meta file. All 3 timed experimental protocol arms ALWAYS pin frozen v3_init
        (ignoring ACTIVE.json) so no intervening learning updates can confound arm comparisons."""
        act = self.policy_dir / "ACTIVE.json"
        force_frozen_init = (self.protocol_arm != "standard")
        if act.exists() and not force_frozen_init:
            a = json.loads(act.read_text())
            meta = json.loads((self.policy_dir / f"{a['version']}_meta.json").read_text())
            np_, lp = self.policy_dir / a["neural"], self.policy_dir / a["logistic"]
            if PART.sha256_file(np_) != meta["sha256"]["neural"] or PART.sha256_file(lp) != meta["sha256"]["logistic"]:
                raise PART.PartitionError(f"active policy {a['version']} does not match its meta hashes")
        else:
            d = ROOT / "agent/policy/v3"; fz = frozen_init_artifact_sha()
            np_, lp = d / "v3_init_neural.pt", d / "v3_init_logistic.json"
            if PART.sha256_file(np_) != fz["v3_init_neural.pt"] or PART.sha256_file(lp) != fz["v3_init_logistic.json"]:
                raise PART.PartitionError("v3_init artifacts do not match the frozen hashes in reclaim_v3_freeze.json")
        self.policy_sha256 = {"neural": PART.sha256_file(np_), "logistic": PART.sha256_file(lp)}
        self.frozen_policy_sha256 = self.policy_sha256["neural"] if force_frozen_init else None
        nr, lg = NeuralRankerV3.load(np_), FeatureMatchedLogistic.load(lp)
        if type(nr) is not NeuralRankerV3 or nr.has_quality_head:
            raise PART.PartitionError("live ranker must be NeuralRankerV3 without an auxiliary quality head")
        return nr, lg

    def policy_info(self):
        return {"neural": self.neural.version, "logistic": self.logistic.version, "auto_accept": AUTO_ACCEPT_ENABLED,
                "neural_has_quality_head": self.neural.has_quality_head, "neural_class": type(self.neural).__name__,
                "neural_sha256": getattr(self, "policy_sha256", {}).get("neural")}

    # ------------------------------------------------------------------ state (replayed from the log)
    def _check_replay_record(self, r):
        """Fail closed: every non-quarantined record must belong to this bucket, to a tile of this session and to the
        tile's canonical partition, under the current canonical manifest."""
        if r.get("bucket") != self.bucket:
            raise PART.PartitionError(f"log {self.log.path} seq={r.get('seq')}: bucket {r.get('bucket')} != session bucket {self.bucket}")
        if r.get("canonical_sha256") != self.canon.sha256:
            raise PART.PartitionError(f"log {self.log.path} seq={r.get('seq')}: logged under canonical manifest {str(r.get('canonical_sha256'))[:12]}, "
                                      f"current is {self.canon.short}; quarantine or re-validate before resuming")
        tid = r.get("tile_id")
        if tid not in self.tiles:
            raise PART.PartitionError(f"log {self.log.path} seq={r.get('seq')}: tile {tid} is not part of this session's canonical tile list")
        t = self.tiles[tid]
        part = self.canon.check_session_tile(self.bucket, t["name"], t["source_image"], strict_allocation=self.data_source == "canonical_allocation")
        if r.get("partition") != part or r.get("source_image") != t["source_image"]:
            raise PART.PartitionError(f"log {self.log.path} seq={r.get('seq')}: partition {r.get('partition')} conflicts with canonical {part}")

    def _replay(self):
        self.status, self.added, self.complete = {}, {}, set()
        self.overlay_shown, self.overlay_ever_shown, self.overlay_toggles = {}, {}, {}
        self.quarantined_skipped = 0
        for r in self.log.records:
            if self.canon.is_quarantined(r):
                self.quarantined_skipped += 1
                continue
            self._check_replay_record(r)
            if r["kind"] == "object":
                self.status[(r["tile_id"], r["obj"])] = r
            elif r["kind"] == "tile" and r["decision"] in ("add_missing", "add_independent_ref"):
                self.added.setdefault(r["tile_id"], []).append(r)
            elif r["kind"] == "tile" and r["decision"] == "complete_tile":
                self.complete.add(r["tile_id"])
            elif r["kind"] == "event" and r["decision"] in ("point_overlay_shown", "point_overlay_hidden"):
                tid = r["tile_id"]
                vis = r["decision"] == "point_overlay_shown"
                self.overlay_shown[tid] = vis
                if vis:
                    self.overlay_ever_shown[tid] = True
                self.overlay_toggles[tid] = self.overlay_toggles.get(tid, 0) + 1
        for tid, recs in self.added.items():
            if tid in self.tiles:
                base = [o for o in self.tiles[tid]["objects"] if o.get("point_source") not in ("human_added", "independent_unanchored")]
                for r in recs:
                    o = r["final_obb"]
                    ps = r.get("point_source") or ("independent_unanchored" if r["decision"] == "add_independent_ref" else "human_added")
                    base.append({"point": [o[0], o[1]], "point_source": ps, "original_obb": o,
                                 "baseline_source": "independent_reference" if ps == "independent_unanchored" else "missing_vehicle_added",
                                 "added_seq": r["seq"]})
                    idx = len(base) - 1
                    if (tid, idx) not in self.status:
                        self.status[(tid, idx)] = dict(r, obj=idx, decision="reference_obb" if self.blinded else "manual_correction_added")
                self.tiles[tid]["objects"] = base

    def visible_objects(self, tid):
        """Blinded sessions only see objects anchored on an independent point (COWC dot / EAGLE point / human-added)."""
        objs = self.tiles[tid]["objects"]
        if self.blinded:
            return [k for k, o in enumerate(objs) if o["point_source"] != "lr_obb_center"]
        return list(range(len(objs)))

    # ------------------------------------------------------------------ candidates + diagnostics + ranking
    def _ensure_blind_ok(self):
        if self.blinded:
            raise BlindedViolation("blinded reference session: agent candidates, rankings and Label Refiner boxes are hidden")
        if self.conventional:
            raise BlindedViolation("conventional inspection baseline: RECLAIM candidates and rankings are hidden")

    def _ctx(self, tid, i):
        t = self.tiles[tid]; s = DS[t["ds"]]; objs = t["objects"]
        return Context(tid, self.img(tid), tuple(objs[i]["point"]), list(objs[i]["original_obb"]), s["gsd_m"], 4.5 / s["gsd_m"],
                       [o["original_obb"] for k, o in enumerate(objs) if k != i], self.adapter(t["ds"]))

    def _object_features(self, tid, i, actions):
        """Run the given procedures for object i; return candidates + diagnostics + descriptor vector."""
        t = self.tiles[tid]; s = DS[t["ds"]]; img = self.img(tid); objs = t["objects"]; o = objs[i]
        ctx = self._ctx(tid, i)
        out = {}
        for a in actions:
            try:
                if ctx.adapter is None and a != "keep_original" and ACTIONS[a].__name__.startswith(("lr_", "a_sam", "a_shadow", "a_symmetric")):
                    raise RuntimeError("SAM disabled")
                c = run_action(a, ctx); out[a] = {"obb": [float(v) for v in c.obb], "ok": bool(c.ok), "cost": float(c.compute_cost)}
            except Exception as e:
                out[a] = {"obb": [float(v) for v in o["original_obb"]], "ok": False, "cost": 0.0, "error": type(e).__name__}
        if tid not in self._grads:
            self._grads[tid] = TileGradients(img)
        pred = None
        if self.use_sam and self._sam is not None:
            self._sam.set((tid, "original"), img); pred = self._sam.predictor
        elif self.use_sam:
            self.adapter(t["ds"]); self._sam.set((tid, "original"), img); pred = self._sam.predictor
        nb_obbs = [q["original_obb"] for k, q in enumerate(objs) if k != i]
        nb_pts = [q["point"] for k, q in enumerate(objs) if k != i]
        cache = {}
        for a, c in out.items():
            d, _ = candidate_diagnostics(c["obb"], c["ok"], o["original_obb"], o["point"], nb_obbs, nb_pts, s["gsd_m"], 4.5 / s["gsd_m"],
                                         self._grads[tid], img.shape, predictor=pred, sam_cache=cache)
            c["diag"] = {k: float(v) for k, v in d.items()}
        src = "fallback" if o["baseline_source"] in ("lr_dropped_placeholder", "fallback") else "sam"
        dg = diagnose(img, o["point"], o["original_obb"], s["gsd_m"], 4.5 / s["gsd_m"], nb_pts, src)
        return out, descriptor_vector(dg["descriptors"]).tolist(), dg["suspected_failure"]

    def candidates(self, tid, i):
        """All 12 candidates for one vehicle, ranked by the active NeuralRankerV3 (logistic + stateless logged too)."""
        self._ensure_blind_ok()
        key = (self.oid(tid, i), self.neural.version, self.logistic.version)
        with self.lock:
            if key in self.cands:
                return self.cands[key]
        # Slow SAM / candidate computation runs under compute_lock only, so tile, image and queue requests
        # (which take self.lock) are never blocked behind it.
        with self.compute_lock:
            with self.lock:
                if key in self.cands:
                    return self.cands[key]
            return self._candidates_compute(tid, i, key)

    def _candidates_compute(self, tid, i, key, is_background=False):
        # caller holds compute_lock; self.lock is NOT held here so GUI reads stay responsive
        t0_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        t0 = time.perf_counter()
        sam_was_loaded = self._sam_loaded_once
        raw_key = self.oid(tid, i)
        pk = self.cache_dir / (hashlib.sha1(f"{raw_key}|{self.tiles[tid]['objects'][i]['original_obb']}|{self.use_sam}".encode()).hexdigest() + ".pkl")
        if pk.exists():
            cache_status = "warm_cache"
            out, x, susp = pickle.loads(pk.read_bytes())
        else:
            out, x, susp = self._object_features(tid, i, ACTION_LIST)
            pk.write_bytes(pickle.dumps((out, x, susp)))
            if not self.use_sam:
                cache_status = "disabled"
            elif not sam_was_loaded and self._sam_loaded_once:
                cache_status = "cold_start"
            else:
                cache_status = "uncached"
        diag = {a: out[a]["diag"] for a in ACTION_LIST}
        F = features_v3(diag, x, ACTION_LIST)
        s_nn = self.neural.scores(F)
        Dm = np.array([[diag[a][n] for n in DIAG_NAMES] for a in ACTION_LIST])
        p_lg = self.logistic.probs(Dm, np.array(x))
        s_st = stateless_diagnostic_scores(diag)
        order = [int(k) for k in np.argsort(-s_nn, kind="stable")]
        res = {"tile_id": tid, "obj": i, "actions": ACTION_LIST, "obbs": [out[a]["obb"] for a in ACTION_LIST],
               "ok": [out[a]["ok"] for a in ACTION_LIST], "diag": [diag[a] for a in ACTION_LIST], "x": x,
               "suspected_failure": susp, "scores_neural": [float(v) for v in s_nn], "probs_logistic": [float(v) for v in p_lg],
               "scores_stateless": [float(s_st[a]) for a in ACTION_LIST], "rank_neural": order,
               "proposed_action": ACTION_LIST[order[0]], "logistic_top_action": ACTION_LIST[int(np.argmax(p_lg))],
               "f_logistic": float(1.0 - p_lg[ACTION_LIST.index("keep_original")]), "p_best_logistic": float(p_lg.max()),
               "policy": self.policy_info(), "compute_s": round(time.perf_counter() - t0, 3), "auto_accept": False,
               "compute_timing": {
                   "compute_start_ts": t0_wall,
                   "compute_end_ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "candidate_compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                   "blocking_compute_ms": 0.0 if is_background else round((time.perf_counter() - t0) * 1000.0, 2),
                   "background_compute_ms": round((time.perf_counter() - t0) * 1000.0, 2) if is_background else 0.0,
                   "sam_load_ms": float(self._sam_load_ms),
                   "cache_status": cache_status,
               }}
        self.cands[key] = res
        self._cand_compute_meta[self.oid(tid, i)] = res["compute_timing"]
        self.fcache[self.oid(tid, i)] = (res["f_logistic"], res["p_best_logistic"])
        return res

    def f_estimate(self, tid, i):
        """f_i = 1 - P_logistic(success | keep_original): probability the ORIGINAL box is wrong (needs only the
        keep_original candidate's diagnostics: 1 SAM decoder call). Cached."""
        k = self.oid(tid, i)
        with self.lock:
            if k in self.fcache:
                return self.fcache[k]
        if self.blinded or self.conventional:
            return None
        with self.compute_lock:   # never hold self.lock while SAM runs (see candidates)
            with self.lock:
                if k in self.fcache:
                    return self.fcache[k]
            return self._f_estimate_compute(tid, i, k)

    def _f_estimate_compute(self, tid, i, k):
        t0 = time.perf_counter()
        pk = self.cache_dir / (hashlib.sha1(f"f|{k}|{self.tiles[tid]['objects'][i]['original_obb']}|{self.use_sam}".encode()).hexdigest() + ".pkl")
        if pk.exists():
            out, x = pickle.loads(pk.read_bytes())
        else:
            out, x, _ = self._object_features(tid, i, ["keep_original"]); pk.write_bytes(pickle.dumps((out, x)))
        self._bg_compute_ms += (time.perf_counter() - t0) * 1000.0
        d = out["keep_original"]["diag"]
        Dm = np.zeros((len(ACTION_LIST), len(DIAG_NAMES))); ko = ACTION_LIST.index("keep_original")
        Dm[ko] = [d[n] for n in DIAG_NAMES]
        p = self.logistic.probs(Dm, np.array(x))[ko]
        self.fcache[k] = (float(1 - p), float(p))
        return self.fcache[k]

    def start_prefetch(self):
        def run():
            for tid in sorted(self.tiles):
                for i in range(len(self.tiles[tid]["objects"])):
                    try:
                        self.f_estimate(tid, i)
                    except Exception:
                        pass
        self._prefetch_thread = threading.Thread(target=run, daemon=True); self._prefetch_thread.start()

    # ------------------------------------------------------------------ queue
    def _decided(self, tid, i):
        r = self.status.get((tid, i))
        return r is not None

    def _active_box(self, tid, i):
        r = self.status.get((tid, i))
        return bool(r is not None and r.get("final_obb") is not None
                    and r.get("decision") not in ("not_vehicle", "mark_duplicate", "duplicate"))

    def tiles_ranked(self, order=ACQ.DEFAULT_STRATEGY):
        if order not in ACQ.STRATEGIES:
            raise ValueError("order must be one of " + ", ".join(ACQ.STRATEGIES))
        with self.lock:
            if self.blinded or self.conventional:
                order = "alpha"         # no model information in blinded or conventional inspection sessions
            recs = []
            for tid, t in self.tiles.items():
                for i in self.visible_objects(tid):
                    fp = self.fcache.get(self.oid(tid, i))
                    f, pb = (fp if fp else (0.0, 0.5))
                    recs.append({"id": self.oid(tid, i), "image": tid, "obj": i, "f": f, "p_best": pb,
                                 "verified": self._decided(tid, i) or tid in self.complete, "flagged": f >= 0.5})
            pub = ACQ.public_view(recs)
            sc = ACQ.scores(pub, order, np.random.default_rng(0)) if order != "alpha" else ACQ.scores(pub, "alpha")
            out = []
            for tid, t in self.tiles.items():
                vis = self.visible_objects(tid)
                done = sum(self._decided(tid, i) for i in vis)
                unv = [self.oid(tid, i) for i in vis if not self._decided(tid, i)]
                row = {"tile_id": tid, "name": t["name"], "city": t["city"], "source_image": t["source_image"], "partition": t["partition"],
                       "n": len(vis), "decided": done, "complete": tid in self.complete,
                       "score": round(max([sc.get(u, 0.0) for u in unv] or [-1.0]), 6)}
                # Active saved boxes (final_obb present and not removed as not_vehicle / duplicate), matching the
                # GUI blindedBoxCount definition, so inactive blinded tiles report saved boxes rather than decided objects.
                row["active_boxes"] = sum(1 for i in vis if self._active_box(tid, i))
                if not self.blinded:
                    row["f_known"] = sum(1 for i in vis if self.oid(tid, i) in self.fcache)
                    row["flagged_unverified"] = sum(1 for i in vis if not self._decided(tid, i) and self.fcache.get(self.oid(tid, i), (0,))[0] >= 0.5)
                out.append(row)
            if order == "alpha":
                out.sort(key=lambda r: (r["complete"], r["name"]))
            else:
                out.sort(key=lambda r: (r["complete"], -r["score"], r["name"]))
            for n, r in enumerate(out):
                r["rank"] = n + 1
            return {"order": order, "tiles": out}

    def tile_view(self, tid):
        with self.lock:
            t = self.tiles[tid]; objs = []
            for i in self.visible_objects(tid):
                o = t["objects"][i]; r = self.status.get((tid, i))
                v = {"obj": i, "point": o["point"], "point_source": o["point_source"],
                     "decision": r["decision"] if r else None, "final_obb": r.get("final_obb") if r else None}
                if self.blinded and r is not None:
                    v["annotation_phase"] = r.get("annotation_phase")
                    v["center_anchored_to_cowc_dot"] = r.get("center_anchored_to_cowc_dot", False)
                if not self.blinded:
                    v.update(original_obb=o["original_obb"], baseline_source=o["baseline_source"],
                             baseline_provenance=classify_baseline_provenance(o))
                    if not self.conventional:
                        fp = self.fcache.get(self.oid(tid, i))
                        v["f"] = None if fp is None else round(fp[0], 3)
                        c = self.cands.get((self.oid(tid, i), self.neural.version, self.logistic.version))
                        if c:
                            v["proposed"] = {"action": c["proposed_action"], "obb": c["obbs"][c["actions"].index(c["proposed_action"])]}
                objs.append(v)
            wo = [o["obj"] for o in objs if o["decision"] is None]
            if not self.blinded and not self.conventional:
                wo.sort(key=lambda i: (-(self.fcache.get(self.oid(tid, i), (0.0,))[0]), i))
            out = {"tile_id": tid, "name": t["name"], "ds": t["ds"], "gsd_m": DS[t["ds"]]["gsd_m"], "city": t["city"],
                   "source_image": t["source_image"], "partition": t["partition"], "bucket": self.bucket,
                   "session_mode": self.session_mode, "protocol_arm": self.protocol_arm, "conventional": self.conventional,
                   "blinded": self.blinded, "objects": objs, "work_order": wo,
                   "complete": tid in self.complete, "n": len(objs), "decided": sum(o["decision"] is not None for o in objs),
                   "imaging_condition": self.condition(tid),
                   "policy": None if (self.blinded or self.conventional) else self.policy_info()}
            if self.blinded:
                out.update(point_free_initial=True, overlay_visible=bool(self.overlay_shown.get(tid, False)),
                           overlay_ever_shown=bool(self.overlay_ever_shown.get(tid, False)),
                           overlay_toggle_count=int(self.overlay_toggles.get(tid, 0)))
            return out

    # ------------------------------------------------------------------ decisions
    def _base_rec(self, tid, kind, decision, timing):
        t = self.tiles[tid]
        pol = {"blinded": True} if self.blinded else ({"conventional_inspection": True} if self.conventional else self.policy_info())
        raw_t = dict(timing or {})
        clean_t = {}
        for k, v in raw_t.items():
            if isinstance(v, bool):
                clean_t[k] = v
            elif isinstance(v, (int, float)):
                clean_t[k] = float(v)
            elif isinstance(v, str):
                clean_t[k] = v
        # Ensure v3.3 normalized human timing fields always exist without double-counting
        td = float(clean_t.get("human_decision_ms", clean_t.get("t_decide_ms", clean_t.get("active_ms", 0.0))))
        te = float(clean_t.get("human_editing_ms", clean_t.get("t_edit_ms", 0.0)))
        ta = td + te
        clean_t.setdefault("human_decision_ms", td)
        clean_t.setdefault("human_editing_ms", te)
        clean_t.setdefault("human_active_ms", ta)
        clean_t.setdefault("t_decide_ms", td)
        clean_t.setdefault("t_edit_ms", te)
        clean_t.setdefault("active_ms", ta)
        clean_t.setdefault("blocking_wait_ms", 0.0)
        clean_t.setdefault("system_overhead_ms", 0.0)
        clean_t.setdefault("idle_break_ms", 0.0)
        clean_t["timing_schema"] = SCHEMA_VERSION
        return {"schema_version": SCHEMA_VERSION, "session_id": self.session_id,
                "kind": kind, "decision": decision, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tile_id": tid, "tile_name": t["name"],
                "bucket": self.bucket, "session_mode": self.session_mode, "protocol_arm": self.protocol_arm,
                "arm_half": self.arm_half, "session_order_index": self.session_order_index,
                "frozen_policy_sha256": self.frozen_policy_sha256,
                "round_id": self.round_id, "pass_id": self.pass_id,
                "annotator": self.annotator, "partition": t["partition"], "city": t["city"], "source_image": t["source_image"],
                "imaging_condition": self.condition(tid), "timing": clean_t,
                "policy": pol,
                "canonical_sha256": self.canon.sha256, "canonical_version": self.canon.version, "data_source": self.data_source}

    def _allowed_decisions(self):
        if self.blinded:
            return REF_DECISIONS
        if self.protocol_arm == "binary_verification":
            return BINARY_ARM_DECISIONS
        if self.protocol_arm == "conventional_inspection":
            return CONVENTIONAL_ARM_DECISIONS
        return DEV_DECISIONS

    def decide(self, tid, i, decision, obb=None, action=None, timing=None, note=""):
        # Populate the candidate cache BEFORE taking self.lock, so a slow SAM computation inside decide
        # never blocks tile / image / queue requests from other threads.
        if not (self.blinded or self.conventional) and tid in self.tiles and i in self.visible_objects(tid):
            try:
                self.candidates(tid, i)
            except Exception:
                pass                                      # re-raised below, inside the validated path
        with self.lock:
            allowed = self._allowed_decisions()
            if decision not in allowed:
                raise ValueError(f"decision {decision} not allowed in {self.session_mode}/{self.protocol_arm}; allowed: {allowed}")
            if i not in self.visible_objects(tid):
                raise BlindedViolation("object not visible in this session")
            o = self.tiles[tid]["objects"][i]
            rec = self._base_rec(tid, "object", decision, timing)
            rec.update(obj=i, point=o["point"], point_source=o["point_source"], note=note)
            prev = self.status.get((tid, i))
            if prev is not None:
                rec["supersedes"] = prev["seq"]
            if self.blinded:
                rec["final_obb"] = canon(obb) if decision == "reference_obb" else None
                if decision == "reference_obb" and (obb is None or len(obb) != 5):
                    raise ValueError("reference_obb needs obb=[cx,cy,L,W,theta]")
                ever = bool(self.overlay_ever_shown.get(tid, False))
                rec["overlay_visible_at_draw"] = bool(self.overlay_shown.get(tid, False))
                rec["overlay_ever_shown_on_tile"] = ever
                rec["annotation_phase"] = "post_overlay_audit" if ever else "pre_overlay_independent"
                rec["center_anchored_to_cowc_dot"] = False
            elif self.conventional:
                rec["original_obb"] = o["original_obb"]
                rec["baseline_source"] = o["baseline_source"]
                rec["baseline_provenance"] = classify_baseline_provenance(o)
                if decision == "keep_original":
                    rec["final_obb"] = o["original_obb"]
                elif decision == "manual_correction":
                    if obb is None or len(obb) != 5:
                        raise ValueError("manual_correction needs the COMPLETE corrected geometry obb=[cx,cy,L,W,theta]")
                    rec["final_obb"] = canon(obb)
                else:
                    rec["final_obb"] = None
                rec["supervision_type"] = "conventional_baseline"
                rec["trainable"] = False
            else:
                c = self.candidates(tid, i)
                rec["original_obb"] = o["original_obb"]; rec["baseline_source"] = o["baseline_source"]
                rec["baseline_provenance"] = classify_baseline_provenance(o)
                rec["candidates"] = {k: c[k] for k in ("actions", "obbs", "ok", "diag", "x", "scores_neural", "probs_logistic", "scores_stateless",
                                                       "rank_neural", "proposed_action", "logistic_top_action", "f_logistic", "suspected_failure")}
                if decision == "approve_candidate":
                    action = action or c["proposed_action"]
                    if action not in ACTION_LIST:
                        raise ValueError("unknown action")
                    rec["approved_action"] = action; rec["approved_was_proposed"] = action == c["proposed_action"]
                    rec["final_obb"] = c["obbs"][ACTION_LIST.index(action)]
                elif decision == "keep_original":
                    rec["final_obb"] = o["original_obb"]
                elif decision == "manual_correction":
                    if obb is None or len(obb) != 5:
                        raise ValueError("manual_correction needs the COMPLETE corrected geometry obb=[cx,cy,L,W,theta]")
                    rec["final_obb"] = canon(obb)
                else:
                    rec["final_obb"] = None
                rec["supervision_type"] = "partial_binary_only" if self.protocol_arm == "binary_verification" else "complete_correction"
                rec["supervision_provenance"] = classify_supervision_provenance(decision)
                ct = dict(c.get("compute_timing") or self._cand_compute_meta.get(self.oid(tid, i)) or {})
                ct["background_compute_ms"] = round(float(self._bg_compute_ms), 2)
                self._bg_compute_ms = 0.0
                rec["compute_timing"] = ct
                rec["trainable"] = is_trainable(rec)
            rec = self.log.append(rec)
            self.status[(tid, i)] = rec
            return {"seq": rec["seq"], "decision": decision, "trainable": rec.get("trainable", False), "tile": self.tile_view(tid)}

    def log_overlay_event(self, tid, visible, timing=None):
        """Log when original COWC/EAGLE points are displayed or hidden for completeness auditing in blinded reference mode."""
        if not self.blinded:
            raise ValueError("overlay audit events are only valid in blinded_reference mode")
        with self.lock:
            if tid not in self.tiles:
                raise ValueError(f"unknown tile {tid}")
            vis = bool(visible)
            n_boxes = sum(1 for (t0, _), r in self.status.items() if t0 == tid and r.get("decision") == "reference_obb")
            self.overlay_shown[tid] = vis
            if vis:
                self.overlay_ever_shown[tid] = True
            self.overlay_toggles[tid] = self.overlay_toggles.get(tid, 0) + 1
            rec = self._base_rec(tid, "event", "point_overlay_shown" if vis else "point_overlay_hidden", timing)
            rec.update(overlay_visible=vis, n_boxes_before_overlay=n_boxes, overlay_toggle_count=self.overlay_toggles[tid])
            rec = self.log.append(rec)
            return {"seq": rec["seq"], "decision": rec["decision"], "overlay_visible": vis,
                    "n_boxes_before_overlay": n_boxes, "tile": self.tile_view(tid)}

    def log_session_event(self, tid, decision, timing=None, note=""):
        """Log explicit session lifecycle events (e.g. session_paused, session_resumed)."""
        if decision not in ("session_paused", "session_resumed", "timing_flush"):
            raise ValueError(f"unsupported session event: {decision}")
        with self.lock:
            tid = tid if tid in self.tiles else next(iter(self.tiles))
            rec = self._base_rec(tid, "event", decision, timing)
            rec["note"] = note
            rec = self.log.append(rec)
            return {"seq": rec["seq"], "decision": decision}

    def add_independent_ref(self, tid, obb, timing=None, note=""):
        """Add an independent reference OBB in blinded mode without anchoring its center to any original COWC dot."""
        if not self.blinded:
            raise ValueError("add_independent_ref is only valid in blinded_reference mode")
        with self.lock:
            if obb is None or len(obb) != 5:
                raise ValueError("add_independent_ref needs obb=[cx,cy,L,W,theta]")
            ever = bool(self.overlay_ever_shown.get(tid, False))
            rec = self._base_rec(tid, "tile", "add_independent_ref", timing)
            rec.update(final_obb=canon(obb), point=[float(obb[0]), float(obb[1])],
                       point_source="independent_unanchored", tag="independent_reference_obb",
                       overlay_visible_at_draw=bool(self.overlay_shown.get(tid, False)),
                       overlay_ever_shown_on_tile=ever,
                       annotation_phase="post_overlay_audit" if ever else "pre_overlay_independent",
                       center_anchored_to_cowc_dot=False, note=note)
            rec = self.log.append(rec)
            self.added.setdefault(tid, []).append(rec)
            self.tiles[tid]["objects"].append({"point": rec["point"], "point_source": "independent_unanchored",
                                               "original_obb": rec["final_obb"], "baseline_source": "independent_reference",
                                               "added_seq": rec["seq"]})
            i = len(self.tiles[tid]["objects"]) - 1
            self.status[(tid, i)] = dict(rec, obj=i, decision="reference_obb")
            return {"seq": rec["seq"], "obj": i, "annotation_phase": rec["annotation_phase"], "tile": self.tile_view(tid)}

    def add_missing(self, tid, obb, timing=None, note=""):
        with self.lock:
            if obb is None or len(obb) != 5:
                raise ValueError("add_missing needs obb=[cx,cy,L,W,theta]")
            rec = self._base_rec(tid, "tile", "add_missing", timing)
            rec.update(final_obb=canon(obb), point=[float(obb[0]), float(obb[1])], point_source="human_added", tag="missing_vehicle_added", note=note)
            if self.blinded:
                ever = bool(self.overlay_ever_shown.get(tid, False))
                rec.update(overlay_visible_at_draw=bool(self.overlay_shown.get(tid, False)),
                           overlay_ever_shown_on_tile=ever,
                           annotation_phase="post_overlay_audit" if ever else "pre_overlay_independent",
                           center_anchored_to_cowc_dot=False)
            rec = self.log.append(rec)
            self.added.setdefault(tid, []).append(rec)
            self.tiles[tid]["objects"].append({"point": rec["point"], "point_source": "human_added", "original_obb": rec["final_obb"],
                                               "baseline_source": "missing_vehicle_added", "added_seq": rec["seq"]})
            i = len(self.tiles[tid]["objects"]) - 1
            # the added vehicle's geometry IS the human decision: record it as decided
            self.status[(tid, i)] = dict(rec, obj=i, decision="reference_obb" if self.blinded else "manual_correction_added")
            return {"seq": rec["seq"], "obj": i, "tile": self.tile_view(tid)}

    def complete_tile(self, tid, timing=None, allow_point_free=False):
        with self.lock:
            vis = self.visible_objects(tid)
            indep = [o for o in self.tiles[tid]["objects"] if o.get("point_source") == "independent_unanchored"]
            if not (self.blinded and allow_point_free and len(indep) > 0):
                left = [i for i in vis if not self._decided(tid, i)]
                if left:
                    raise ValueError(f"{len(left)} vehicles on this tile have no decision yet: {left[:10]}")
            rec = self._base_rec(tid, "tile", "complete_tile", timing)
            rec["n_objects"] = len(vis)
            if self.blinded:
                rec["n_independent_boxes"] = len(indep)
                rec["overlay_ever_shown"] = bool(self.overlay_ever_shown.get(tid, False))
                rec["overlay_toggle_count"] = int(self.overlay_toggles.get(tid, 0))
            rec = self.log.append(rec); self.complete.add(tid)
            return {"seq": rec["seq"], "tile": self.tile_view(tid)}

    # ------------------------------------------------------------------ outputs
    def final_labels(self, tid):
        """Complete-image label set after human review: duplicates / not_vehicle / quarantine are excluded;
        undecided vehicles keep their original box (dev) or are absent (blinded reference)."""
        out = []
        for i in range(len(self.tiles[tid]["objects"])):
            r = self.status.get((tid, i))
            if r is None:
                if not self.blinded and self.tiles[tid]["objects"][i]["point_source"] != "human_added":
                    out.append(self.tiles[tid]["objects"][i]["original_obb"])
                continue
            if r.get("final_obb") is not None and r["decision"] not in ("mark_duplicate", "not_vehicle", "quarantine", "uncertain"):
                out.append(r["final_obb"])
        return out

    def summary(self):
        recs = self.log.records
        by = {}
        for r in recs:
            by[r["decision"]] = by.get(r["decision"], 0) + 1
        return {"bucket": self.bucket, "session_mode": self.session_mode, "protocol_arm": self.protocol_arm,
                "arm_half": self.arm_half, "session_order_index": self.session_order_index,
                "frozen_policy_sha256": self.frozen_policy_sha256,
                "excluded_protocol_arm_tiles": self.excluded_protocol_arm_tiles,
                "conventional": self.conventional, "blinded": self.blinded, "round_id": self.round_id,
                "pass_id": self.pass_id, "tiles": len(self.tiles), "tiles_complete": len(self.complete), "records": len(recs),
                "decisions": by, "active_ms_total": sum(r["timing"].get("active_ms", 0) for r in recs),
                "trainable_records": sum(1 for r in recs if r.get("trainable")), "log": str(self.log.path),
                "policy": None if (self.blinded or self.conventional) else self.policy_info(), "canonical": self.canon.banner(self.bucket),
                "data_source": self.data_source, "quarantined_records_skipped": getattr(self, "quarantined_skipped", 0),
                "tile_partitions": sorted({t["partition"] for t in self.tiles.values()}),
                "tile_source_mosaics": sorted({t["source_image"] for t in self.tiles.values()})}

    # ------------------------------------------------------------------ operational policy update (dev feedback only)
    def policy_update(self, note=""):
        if self.protocol_arm != "standard":
            raise PolicyLeakError(f"policy updates are blocked during timed experimental protocol arm {self.protocol_arm!r} (all 3 arms must stay on frozen v3_init)")
        if self.blinded or self.bucket != "cowc_feedback_pool" or not self.canon.bucket(self.bucket)["policy_training"]:
            raise PolicyLeakError(f"policy updates are only allowed from cowc_feedback_pool dev_feedback sessions (this: {self.bucket}/{self.session_mode})")
        with self.lock:
            recs, agg_meta = collect_cumulative_dev_records(self.workdir / "logs/v3", validate_integrity=True)
            return fit_and_save_policy(recs, self.policy_dir, note, self.neural.version, self, agg_meta=agg_meta)


def fit_and_save_policy(recs, policy_dir, note="", parent="v3_init", agent=None, agg_meta=None):
    """Frozen update rule: refit NeuralRankerV3 + feature-matched logistic from scratch on the EAGLE v3_init set
    plus every trainable COWC full-vector record (same hyper-parameters, seed 0)."""
    for r in recs:
        assert_trainable(r)
    zp = ROOT / "agent/policy/v3/eagle_init_training_set.npz"
    if PART.sha256_file(zp) != frozen_init_artifact_sha()["eagle_init_training_set.npz"]:
        raise PolicyLeakError("EAGLE init training set does not match its frozen hash (replay source changed)")
    canon = PART.load_canonical()
    for src in load_freeze()["dataset_partitions"]["eagle_authorized_dev"]["source_images"]:
        canon.assert_simulated_policy_source(src)
    z = np.load(zp)
    Fs, Ys = list(z["F"]), list(z["Y"]); Ds, Xs = list(z["D"]), list(z["X"])
    for r in recs:
        c = r["candidates"]; fv = SUP.full_vector(r)
        diag = dict(zip(c["actions"], c["diag"]))
        Fs.append(features_v3(diag, c["x"], c["actions"])); Ys.append(fv)
        Ds.append(np.array([[diag[a][n] for n in DIAG_NAMES] for a in c["actions"]])); Xs.append(np.array(c["x"], float))
    policy_dir = Path(policy_dir); policy_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while (policy_dir / f"v3_r{n}_neural.pt").exists():
        n += 1
    ver = f"v3_r{n}"
    nr = NeuralRankerV3(seed=0, version=ver).fit(np.array(Fs, np.float32), np.array(Ys, np.float32))
    lg = FeatureMatchedLogistic(ACTION_LIST, version=ver + "_logistic").fit(Ds, Xs, full_vectors=Ys)
    h1 = nr.save(policy_dir / f"{ver}_neural.pt"); h2 = lg.save(policy_dir / f"{ver}_logistic.json")
    sample_ids = sorted(f"{r['tile_id']}#{r['obj']}@{r['round_id']}:{r['seq']}" for r in recs)
    sup_counts = {
        "manual_correction": sum(1 for r in recs if r["decision"] == "manual_correction"),
        "approve_candidate": sum(1 for r in recs if r["decision"] == "approve_candidate"),
        "keep_original": sum(1 for r in recs if r["decision"] == "keep_original"),
    }
    meta = {
        "version": ver,
        "parent": parent,
        "n_cowc_records": len(recs),
        "n_eagle_init": int(len(z["F"])),
        "training_sample_ids": sample_ids,
        "supervision_counts": sup_counts,
        "supervision_note": "manual_correction = independent human geometric correction; approve_candidate = approved candidate geometry (NOT independent GT); keep_original = retained original geometry",
        "source_log_files": (agg_meta or {}).get("source_log_files", []),
        "cumulative_interaction_cost_ms": (agg_meta or {}).get("cumulative_interaction_cost_ms", 0.0),
        "training_config": {"seed": 0, "neural_class": "NeuralRankerV3", "logistic_class": "FeatureMatchedLogistic", "auto_accept": False},
        "note": note,
        "sha256": {"neural": h1, "logistic": h2, "eagle_init_training_set": PART.sha256_file(zp)},
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seqs": [r["seq"] for r in recs],
    }
    (policy_dir / f"{ver}_meta.json").write_text(json.dumps(meta, indent=1))
    (policy_dir / "ACTIVE.json").write_text(json.dumps({"neural": f"{ver}_neural.pt", "logistic": f"{ver}_logistic.json", "version": ver}))
    if agent is not None:
        agent.neural, agent.logistic = nr, lg
        agent.fcache.clear()
        agent.log.append(dict(agent._base_rec(next(iter(agent.tiles)), "event", "policy_update", {}), meta=meta))
    return meta
