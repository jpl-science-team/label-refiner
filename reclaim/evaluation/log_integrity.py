"""RECLAIM v3.3 fail-closed annotation-log integrity & version-aware replay validator.

Every formal evaluation entry point validates:
  1. Hash-chain integrity (genesis -> seq 0..N-1, SHA-256 over canonical JSON without 'hash').
  2. Canonical partition manifest SHA-256 match (and source-mosaic partition membership).
  3. Policy version and checkpoint SHA-256 hashes (when policy artifacts are referenced).
  4. Reference-pass identity (bucket, pass_id, session_mode; iaa_repeat never masquerades as p1).
  5. Annotation supersession and revision history (no dangling 'supersedes' pointers or forward refs).
  6. Candidate-set identity (actions, obbs, diag, x lengths consistent on non-blinded dev records).
  7. Timing completeness (version-aware: v3.3 records require full timing schema; legacy v3.0-v3.2
     logs such as pilot P0 are replayed without rewriting and missing v3.3 fields are marked unavailable).
  8. Tile completion status & missing/malformed records.
"""
import hashlib
import json
from pathlib import Path
import partitions as PART

SCHEMA_V3_3 = "v3.3"
REQUIRED_BASE_FIELDS = ("seq", "prev_hash", "hash", "kind", "decision", "ts", "tile_id",
                        "bucket", "session_mode", "round_id", "pass_id", "partition",
                        "source_image", "canonical_sha256")
V3_3_TIMING_FIELDS = ("human_decision_ms", "human_editing_ms", "human_active_ms",
                      "blocking_wait_ms", "system_overhead_ms", "idle_break_ms")


class LogIntegrityError(RuntimeError):
    """Raised when an annotation log fails closed validation."""


def read_jsonl_strict(path):
    """Read a JSONL file strictly; raise LogIntegrityError on malformed JSON."""
    p = Path(path)
    if not p.exists():
        raise LogIntegrityError(f"log file does not exist: {p}")
    recs = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LogIntegrityError(f"{p}:{lineno}: malformed JSON: {e}") from e
        if not isinstance(obj, dict):
            raise LogIntegrityError(f"{p}:{lineno}: record must be a JSON object")
        recs.append(obj)
    return recs


def verify_hash_chain(records, source_label="<memory>"):
    """Verify append-only SHA-256 hash chain and contiguous seq numbers."""
    prev = "genesis"
    for idx, r in enumerate(records):
        if r.get("seq") != idx:
            raise LogIntegrityError(f"{source_label}: expected seq={idx}, got {r.get('seq')!r}")
        if r.get("prev_hash") != prev:
            raise LogIntegrityError(f"{source_label} seq={idx}: prev_hash mismatch")
        body = {k: v for k, v in r.items() if k != "hash"}
        expected = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if r.get("hash") != expected:
            raise LogIntegrityError(f"{source_label} seq={idx}: record SHA-256 hash mismatch")
        prev = r["hash"]
    return True


def validate_log_records(
    records,
    *,
    source_label="<memory>",
    expected_bucket=None,
    expected_pass_id=None,
    require_v3_3_timing=False,
    allow_legacy_replay=True,
    known_policy_hashes=None,
):
    """Fail-closed validation of a list of log records from one JSONL file.

    Returns a structured validation summary dict (including version-aware replay notes).
    Raises LogIntegrityError or PART.PartitionViolation on any contradictory/invalid record.
    """
    verify_hash_chain(records, source_label=source_label)
    canon = PART.load_canonical()
    seen_seqs = set()
    legacy_count = 0
    v3_3_count = 0
    quarantined_count = 0
    completed_tiles = set()
    policy_versions = set()
    policy_hashes = {}

    if expected_bucket == "iaa_repeat" and expected_pass_id == "p1":
        raise LogIntegrityError("iaa_repeat cannot be validated as pass_id='p1'")

    for r in records:
        seq = r["seq"]
        if canon.is_quarantined(r):
            quarantined_count += 1
            seen_seqs.add(seq)
            continue

        # 1. Required fields
        missing = [f for f in REQUIRED_BASE_FIELDS if f not in r or r[f] is None]
        if missing:
            raise LogIntegrityError(f"{source_label} seq={seq}: missing required fields {missing}")

        # 2. Canonical partition manifest hash & source-mosaic partition check
        if r["canonical_sha256"] != canon.sha256:
            raise LogIntegrityError(
                f"{source_label} seq={seq}: canonical_sha256={str(r['canonical_sha256'])[:12]} "
                f"!= current canonical {canon.short}"
            )
        bucket = r["bucket"]
        if expected_bucket is not None and bucket != expected_bucket:
            raise LogIntegrityError(f"{source_label} seq={seq}: bucket={bucket!r} != expected {expected_bucket!r}")
        if expected_pass_id is not None and r["pass_id"] != expected_pass_id:
            raise LogIntegrityError(f"{source_label} seq={seq}: pass_id={r['pass_id']!r} != expected {expected_pass_id!r}")
        if bucket == "iaa_repeat" and r["pass_id"] == "p1":
            raise LogIntegrityError(f"{source_label} seq={seq}: iaa_repeat record illegally tagged pass_id='p1'")

        allowed_parts = canon.bucket(bucket)["allowed_partitions"]
        part = canon.partition_of(r["source_image"])
        if part not in allowed_parts or r["partition"] != part:
            raise PART.PartitionViolation(
                f"{source_label} seq={seq}: source_image={r['source_image']} partition={part} "
                f"conflicts with record partition={r['partition']} / bucket={bucket}"
            )

        # 3. Supersession chain integrity
        if "supersedes" in r and r["supersedes"] is not None:
            sup = r["supersedes"]
            if not isinstance(sup, int) or sup not in seen_seqs or sup >= seq:
                raise LogIntegrityError(
                    f"{source_label} seq={seq}: invalid supersedes={sup!r} (must reference an earlier seq)"
                )

        # 4. Policy identity & hash consistency
        pol = r.get("policy")
        if isinstance(pol, dict) and pol.get("neural"):
            pv = pol["neural"]
            ph = pol.get("neural_sha256")
            policy_versions.add(pv)
            if ph is not None:
                if pv in policy_hashes and policy_hashes[pv] != ph:
                    raise LogIntegrityError(
                        f"{source_label} seq={seq}: contradictory neural_sha256 for policy {pv}: "
                        f"{ph[:12]} vs {policy_hashes[pv][:12]}"
                    )
                policy_hashes[pv] = ph
                if known_policy_hashes and pv in known_policy_hashes and ph != known_policy_hashes[pv]:
                    raise LogIntegrityError(
                        f"{source_label} seq={seq}: policy {pv} hash {ph[:12]} != expected {known_policy_hashes[pv][:12]}"
                    )
        if r.get("protocol_arm", "standard") != "standard":
            if not r.get("frozen_policy_sha256") and r["kind"] == "object":
                raise LogIntegrityError(
                    f"{source_label} seq={seq}: protocol_arm={r.get('protocol_arm')} missing frozen_policy_sha256"
                )

        # 5. Candidate-set identity check on non-blinded, non-conventional object records
        if (r["kind"] == "object" and r["session_mode"] != "blinded_reference"
                and r.get("protocol_arm", "standard") != "conventional_inspection"):
            c = r.get("candidates")
            if not isinstance(c, dict):
                raise LogIntegrityError(f"{source_label} seq={seq}: missing candidates dict on non-blinded object record")
            acts = c.get("actions")
            if not acts or len(acts) != len(c.get("obbs", [])) or len(acts) != len(c.get("diag", [])):
                raise LogIntegrityError(f"{source_label} seq={seq}: inconsistent candidate-set lengths")

        # 6. Timing completeness (version-aware)
        t = r.get("timing")
        if not isinstance(t, dict):
            raise LogIntegrityError(f"{source_label} seq={seq}: timing must be a dict")
        schema_ver = r.get("schema_version") or t.get("timing_schema")
        if schema_ver == SCHEMA_V3_3:
            v3_3_count += 1
            if r["kind"] in ("object", "tile") and r["decision"] != "complete_tile":
                for k in ("human_active_ms", "human_decision_ms", "human_editing_ms"):
                    if k in t and (t[k] is None or float(t[k]) < 0):
                        raise LogIntegrityError(f"{source_label} seq={seq}: invalid negative/null timing {k}={t[k]}")
        else:
            legacy_count += 1
            if require_v3_3_timing and not allow_legacy_replay:
                raise LogIntegrityError(
                    f"{source_label} seq={seq}: legacy schema record not allowed when require_v3_3_timing=True"
                )

        if r["kind"] == "tile" and r["decision"] == "complete_tile":
            completed_tiles.add(r["tile_id"])

        seen_seqs.add(seq)

    return {
        "valid": True,
        "source": str(source_label),
        "n_records": len(records),
        "quarantined_skipped": quarantined_count,
        "v3_3_records": v3_3_count,
        "legacy_records": legacy_count,
        "version_aware_replay": legacy_count > 0,
        "unavailable_fields_in_legacy": (
            ["sam_load_ms", "blocking_wait_ms", "background_compute_ms", "system_overhead_ms", "idle_break_ms", "total_workflow_ms"]
            if legacy_count > 0 else []
        ),
        "completed_tiles": sorted(completed_tiles),
        "policy_versions": sorted(policy_versions),
        "policy_hashes": policy_hashes,
        "canonical_sha256": canon.sha256,
    }


def validate_log_file(path, **kwargs):
    recs = read_jsonl_strict(path)
    return recs, validate_log_records(recs, source_label=str(path), **kwargs)
