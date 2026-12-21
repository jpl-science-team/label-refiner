"""RECLAIM v3.1 canonical partition enforcement (single shared module; fail closed).

Every GUI session, policy update / replay / procedural-memory read, candidate-generation job, dataset export and
detector-training export resolves partitions ONLY through this module, which reads ONE immutable manifest:

    manifests/canonical_partitions.json  (+ .sha256 sidecar, + the hash pinned below in CANONICAL_SHA256)

Rules (authorized by Bridgit, [t655u]):
  * split unit = source mosaic / source image; every tile, object, cached feature and degraded / resampled
    derivative inherits the partition of its source mosaic (resolved from its identifier) and can never cross splits;
  * an identifier that resolves to no source, or to two different sources, raises PartitionError (fail closed);
  * sealed data (Potsdam, Columbus, reserved EAGLE final test) raises SealedAccessError - there is NO override flag,
    environment variable or query parameter; access needs a new canonical manifest version authorized by Bridgit;
  * EAGLE images awaiting Bridgit's approval (dev_calibration / dev_validation) raise PendingAuthorizationError;
  * only cowc_dev_feedback records from the cowc_feedback_pool bucket may ever update the repair policy;
  * only cowc_dev_feedback imagery may enter COWC downstream detector training; Vaihingen is validation only;
  * quarantined feedback records (quarantine/QUARANTINE_MANIFEST.json) are preserved verbatim but never replayed,
    never trained on and never exported.
"""
import hashlib, json, re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANONICAL_PATH = ROOT / "manifests" / "canonical_partitions.json"
QUARANTINE_PATH = ROOT / "quarantine" / "QUARANTINE_MANIFEST.json"
# pinned: replacing the manifest AND its sidecar still fails closed
CANONICAL_SHA256 = "faa1405aed19314a329bac05fd3b1e614ccb66d2e8fa244a5542937f18097e12"
SEALED_MARKERS = ("potsdam", "columbus", "final_test")


class PartitionError(RuntimeError):
    """Unknown, missing or conflicting partition assignment, or a manifest that fails verification."""


class SealedAccessError(PartitionError, PermissionError):
    pass


class PendingAuthorizationError(PartitionError, PermissionError):
    pass


class PartitionViolation(PartitionError, PermissionError):
    """A sample is used in a way its canonical partition forbids (feedback, policy training, detector training)."""


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def assert_not_sealed(identifier):
    s = str(identifier).lower()
    for m in SEALED_MARKERS:
        if m in s:
            raise SealedAccessError(f"sealed final-evaluation data cannot be loaded (no override exists): {identifier}")


def _norm(s):
    return re.sub(r"\.(jpe?g|png|tiff?)$", "", str(s).replace("\\", "/").split("/")[-1], flags=re.I).lower()


class Canonical:
    def __init__(self, path, data, sha):
        self.path, self.data, self.sha256 = Path(path), data, sha
        self.version = data["manifest_version"]
        self.short = sha[:12]
        self.partitions = data["partitions"]
        self.buckets = data["buckets"]
        self.source_partition = {}
        for pname, p in self.partitions.items():
            for s in p.get("source_mosaics", []) + p.get("source_images", []):
                k = _norm(s)
                if k in self.source_partition and self.source_partition[k] != pname:
                    raise PartitionError(f"canonical manifest assigns {s} to two partitions")
                self.source_partition[k] = pname
        self.pending = {}
        for role, imgs in self.partitions["eagle_pending_authorization"]["images_by_proposed_role"].items():
            for s in imgs:
                self.pending[_norm(s)] = role
        self.tile_bucket = {}
        for b, d in self.buckets.items():
            for n in d.get("tiles", []):
                self.tile_bucket.setdefault(n, set()).add(b)
        self.quarantine = load_quarantine()

    # -------------------------------------------------------------- resolution
    def resolve_source(self, identifier):
        """Source mosaic / image of ANY identifier (tile id, tile name, file path, derivative name). Fail closed."""
        assert_not_sealed(identifier)
        s = str(identifier).replace("\\", "/").lower()
        hits = {k for k in self.source_partition if k in s}
        pend = {k for k in self.pending if k in s}
        if pend:
            raise PendingAuthorizationError(f"EAGLE image awaiting Bridgit's explicit approval cannot be loaded: {identifier}")
        # drop hits that are substrings of a longer hit (none exist today; guards future names)
        hits = {h for h in hits if not any(h != o and h in o for o in hits)}
        if len(hits) > 1:
            raise PartitionError(f"conflicting partition assignment: {identifier} matches sources {sorted(hits)}")
        if not hits:
            raise PartitionError(f"unknown partition: {identifier} matches no source in canonical manifest {self.version}")
        return hits.pop()

    def partition_of(self, identifier):
        return self.source_partition[self.resolve_source(identifier)]

    # -------------------------------------------------------------- buckets / GUI sessions
    def bucket(self, name):
        if name not in self.buckets:
            raise PartitionError(f"unknown bucket {name!r}; canonical buckets: {sorted(self.buckets)}")
        return self.buckets[name]

    def check_session_tile(self, bucket, tile_name, source_image, claimed_partition=None, strict_allocation=True):
        """Partition a tile is logged under in this bucket. Raises unless the tile's source mosaic is allowed in the
        bucket and (strict) the tile is in the bucket's frozen tile list."""
        b = self.bucket(bucket)
        p_name = self.partition_of(tile_name)
        p_src = self.partition_of(source_image)
        if p_name != p_src or self.resolve_source(tile_name) != self.resolve_source(source_image):
            raise PartitionError(f"conflicting partition assignment: tile {tile_name} vs source {source_image}")
        if p_src not in b["allowed_partitions"]:
            raise PartitionViolation(f"{tile_name}: source {source_image} is in partition {p_src}, which is not allowed in bucket "
                                     f"{bucket} (allowed: {b['allowed_partitions']})")
        if strict_allocation and tile_name not in set(b["tiles"]):
            raise PartitionViolation(f"{tile_name} is not in the frozen tile list of bucket {bucket}")
        rec_part = b["record_partition"] if b["record_partition"] != "from_source" else p_src
        if claimed_partition is not None and claimed_partition != rec_part:
            raise PartitionError(f"conflicting partition assignment for {tile_name}: claimed {claimed_partition}, canonical {rec_part}")
        return rec_part

    def banner(self, bucket):
        b = self.bucket(bucket)
        allowed = sorted({s for p in b["allowed_partitions"] for s in self.partitions[p].get("source_mosaics", []) + self.partitions[p].get("source_images", [])})
        return {"manifest": "manifests/canonical_partitions.json", "manifest_version": self.version, "sha256": self.sha256, "sha256_short": self.short,
                "bucket": bucket, "canonical_partition": b["record_partition"] if b["record_partition"] != "from_source" else "+".join(b["allowed_partitions"]),
                "allowed_partitions": b["allowed_partitions"], "allowed_source_mosaics": allowed, "policy_training": b["policy_training"],
                "formal_analysis": b["formal_analysis"], "n_tiles": len(b.get("tiles", []))}

    # -------------------------------------------------------------- policy training / replay / procedural memory
    def is_quarantined(self, rec):
        return rec.get("hash") in self.quarantine

    def assert_policy_trainable(self, rec):
        """The ONLY gate for data entering the repair policy (fit, replay, cached features, procedural memory)."""
        if self.is_quarantined(rec):
            raise PartitionViolation(f"record {rec.get('hash', '')[:12]} is quarantined and can never train the policy")
        src = rec.get("source_image") or rec.get("tile_name") or rec.get("tile_id")
        p = self.partition_of(src)
        if p != "cowc_dev_feedback":
            raise PartitionViolation(f"record from {src} (partition {p}) must never update the repair policy")
        if rec.get("tile_name") is not None and self.partition_of(rec["tile_name"]) != p:
            raise PartitionError(f"conflicting partition assignment in record seq={rec.get('seq')}")
        if rec.get("bucket") != "cowc_feedback_pool" or rec.get("partition") != "cowc_dev_feedback":
            raise PartitionViolation(f"record seq={rec.get('seq')} bucket={rec.get('bucket')} partition={rec.get('partition')} cannot train the policy")
        if rec.get("canonical_sha256") not in (None, self.sha256):
            raise PartitionError(f"record seq={rec.get('seq')} was logged under a different canonical manifest")
        if rec.get("data_source", "canonical_allocation") == "canonical_allocation" and rec.get("tile_name") not in set(self.buckets["cowc_feedback_pool"]["tiles"]):
            raise PartitionViolation(f"{rec.get('tile_name')} is not a frozen cowc_feedback_pool tile")
        return True

    def assert_simulated_policy_source(self, source_image):
        """Simulated (expert-geometry) policy pre-training: only the 3 authorized EAGLE dev images."""
        p = self.partition_of(source_image)
        if p != "eagle_authorized_dev":
            raise PartitionViolation(f"{source_image} (partition {p}) cannot be used for simulated policy pre-training")
        return True

    # -------------------------------------------------------------- dataset / detector exports
    def assert_detector_training(self, identifier):
        p = self.partition_of(identifier)
        if not self.partitions[p].get("detector_training", False):
            raise PartitionViolation(f"{identifier} (partition {p}) must never enter downstream detector training")
        return p

    def assert_detector_validation(self, identifier):
        p = self.partition_of(identifier)
        if not self.partitions[p].get("detector_validation", False):
            raise PartitionViolation(f"{identifier} (partition {p}) is not detector-development validation data")
        return p

    def assert_annotation_eval(self, identifier):
        p = self.partition_of(identifier)
        if not self.partitions[p].get("annotation_evaluation", False):
            raise PartitionViolation(f"{identifier} (partition {p}) is not independent annotation-evaluation data")
        return p


def load_quarantine(path=QUARANTINE_PATH):
    path = Path(path)
    if not path.exists():
        return frozenset()
    side = path.with_suffix(".sha256")
    if not side.exists() or side.read_text().split()[0] != sha256_file(path):
        raise PartitionError(f"quarantine manifest {path} fails its sha256 check")
    q = json.loads(path.read_text())
    return frozenset(h for e in q["entries"] for h in e["record_hashes"])


@lru_cache(maxsize=4)
def _load(path_str, pinned):
    path = Path(path_str)
    if not path.exists():
        raise PartitionError(f"canonical partition manifest missing: {path}")
    sha = sha256_file(path)
    side = path.with_suffix(".sha256")
    if not side.exists() or side.read_text().split()[0] != sha:
        raise PartitionError(f"canonical partition manifest {path} does not match its .sha256 sidecar")
    if pinned and sha != CANONICAL_SHA256:
        raise PartitionError(f"canonical partition manifest sha256 {sha} != pinned {CANONICAL_SHA256}")
    data = json.loads(path.read_text())
    for rel, h in data["referenced_manifests"].items():
        p = ROOT / rel
        if not p.exists() or sha256_file(p) != h:
            raise PartitionError(f"referenced manifest {rel} is missing or changed (expected sha256 {h})")
    return Canonical(path, data, sha)


def load_canonical(path=None):
    """The canonical manifest (verified: sidecar, pinned hash, every referenced manifest). Raises PartitionError."""
    p = Path(path) if path else CANONICAL_PATH
    return _load(str(p.resolve()), p.resolve() == CANONICAL_PATH.resolve())
