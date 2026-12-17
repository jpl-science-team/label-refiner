#!/usr/bin/env python3
"""Generate the deterministic, stratified, disjoint 3-arm human-feedback timing comparison manifest (v3.2).

Draws 18 comparable tiles strictly from the frozen canonical cowc_feedback_pool (cowc_dev_feedback mosaics only):
  * binary_verification     (6 tiles): binary approve/keep/reject/flag only, geometry editor disabled
  * complete_correction     (6 tiles): complete geometric OBB correction enabled
  * conventional_inspection (6 tiles): raw original VS Label Refiner boxes only, no RECLAIM candidates/ranking

All 3 arms start from the exact same frozen v3_init policy with no intervening learning updates.
Session order uses an ABCCBA mirror-counterbalanced 2-half schedule (3 tiles per arm per half: 1 dense,
1 medium, 1 sparse) so every arm has the exact same mean serial position (3.5 of 6 sessions), minimizing
fatigue and practice confounds with low mode-switching overhead.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import partitions as PART

SEED = 20261217
ARMS = ("binary_verification", "complete_correction", "conventional_inspection")


def main():
    canon = PART.load_canonical()
    staged = json.loads((ROOT / "manifests/cowc_v3_staged_manifest.json").read_text())
    pool = set(staged["allocation"]["cowc_feedback_pool"])
    alloc = staged["allocated_tiles"]

    by_stratum = {}
    for name in sorted(pool):
        t = alloc[name]
        canon.check_session_tile("cowc_feedback_pool", t["name"], t["mosaic"], "cowc_dev_feedback")
        by_stratum.setdefault((t["mosaic"], t["density_bin"]), []).append(t)
    for k in by_stratum:
        by_stratum[k].sort(key=lambda t: (t["n_dots"], t["name"]))

    # 6 matched triplets (18 tiles total, 6 per arm) covering all 4 dev mosaics & all 3 density strata.
    # Half 1 = triplets 0, 2, 4 (1 dense, 1 medium, 1 sparse); Half 2 = triplets 1, 3, 5 (1 dense, 1 medium, 1 sparse).
    stratum_plan = [
        ("Toronto_ISPRS_03553", "dense(>=40)", 1),
        ("Toronto_ISPRS_03559", "dense(>=40)", 2),
        ("Toronto_ISPRS_03553", "medium(10-39)", 1),
        ("Toronto_ISPRS_03559", "medium(10-39)", 2),
        ("Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001", "sparse(<10)", 1),
        ("Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0003", "sparse(<10)", 2),
    ]

    rng = np.random.default_rng(SEED)
    arm_tiles = {a: [] for a in ARMS}
    arm_halves = {a: {1: [], 2: []} for a in ARMS}
    triplets = []
    used = set()
    for mosaic, dbin, half in stratum_plan:
        cand = [t for t in by_stratum[(mosaic, dbin)] if t["name"] not in used]
        assert len(cand) >= 3, f"not enough tiles in {(mosaic, dbin)}"
        mid = len(cand) // 2
        start = max(0, min(mid - 1, len(cand) - 3))
        trip = cand[start:start + 3]
        perm = list(rng.permutation(ARMS))
        t_rec = {"mosaic": mosaic, "density_bin": dbin, "half": half, "assignment": {}}
        for arm, tile in zip(perm, trip):
            arm_tiles[arm].append(tile["name"])
            arm_halves[arm][half].append(tile["name"])
            used.add(tile["name"])
            t_rec["assignment"][arm] = {"tile": tile["name"], "n_dots": tile["n_dots"]}
        triplets.append(t_rec)

    all_assigned = [x for a in ARMS for x in arm_tiles[a]]
    assert len(all_assigned) == len(set(all_assigned)) == 18
    assert set(all_assigned).issubset(pool)

    # ABCCBA mirror-counterbalanced 2-half session order (seeded random Half 1 order, reversed in Half 2)
    half1_order = [str(x) for x in rng.permutation(ARMS)]
    half2_order = list(reversed(half1_order))
    schedule = []
    for idx, arm in enumerate(half1_order, start=1):
        ts = sorted(arm_halves[arm][1])
        schedule.append({
            "session_order_index": idx,
            "half": 1,
            "arm": arm,
            "round_id": f"ARM_H1_{idx}_{arm[:4].upper()}",
            "n_tiles": len(ts),
            "n_vehicles_dots": sum(alloc[n]["n_dots"] for n in ts),
            "tiles": ts,
        })
    for offset, arm in enumerate(half2_order, start=1):
        idx = 3 + offset
        ts = sorted(arm_halves[arm][2])
        schedule.append({
            "session_order_index": idx,
            "half": 2,
            "arm": arm,
            "round_id": f"ARM_H2_{idx}_{arm[:4].upper()}",
            "n_tiles": len(ts),
            "n_vehicles_dots": sum(alloc[n]["n_dots"] for n in ts),
            "tiles": ts,
        })

    # Verify exact ABCCBA mean serial position balance (3.5 for every arm)
    for arm in ARMS:
        pos = [s["session_order_index"] for s in schedule if s["arm"] == arm]
        assert len(pos) == 2 and abs(sum(pos) / 2.0 - 3.5) < 1e-9

    summary = {}
    for arm in ARMS:
        ts = [alloc[n] for n in arm_tiles[arm]]
        summary[arm] = {
            "n_tiles": len(ts),
            "n_vehicles_dots": sum(t["n_dots"] for t in ts),
            "mosaics": sorted({t["mosaic"] for t in ts}),
            "density_bins": {b: sum(1 for t in ts if t["density_bin"] == b) for b in ("sparse(<10)", "medium(10-39)", "dense(>=40)")},
            "tiles": sorted(arm_tiles[arm]),
            "half_1_tiles": sorted(arm_halves[arm][1]),
            "half_2_tiles": sorted(arm_halves[arm][2]),
            "mean_serial_position": 3.5,
        }

    doc = {
        "version": "v3.2-protocol-arms-2",
        "seed": SEED,
        "canonical_manifest_version": canon.version,
        "canonical_manifest_sha256": canon.sha256,
        "source_bucket": "cowc_feedback_pool",
        "source_partition": "cowc_dev_feedback",
        "subset_of_cowc_feedback_pool": True,
        "excluded_from_standard_feedback_session": True,
        "standard_feedback_remaining_tiles": len(pool) - len(all_assigned),
        "frozen_policy_required": "v3_init",
        "policy_updates_blocked": True,
        "disjoint_verified": True,
        "n_total_tiles": 18,
        "counterbalancing": {
            "design": "ABCCBA mirror-counterbalanced 2-half schedule (3 tiles/arm/half, balanced across dense/medium/sparse)",
            "half_1_order": half1_order,
            "half_2_order": half2_order,
            "mean_serial_position_per_arm": 3.5,
            "schedule": schedule,
        },
        "arm_descriptions": {
            "binary_verification": "Timed binary verification only (approve_candidate / keep_original / reject_candidate / duplicate / not_vehicle / quarantine); manual OBB geometry editor disabled; frozen v3_init policy.",
            "complete_correction": "Timed complete geometric correction (full RECLAIM dev_feedback workflow with complete OBB editing); frozen v3_init policy.",
            "conventional_inspection": "Timed conventional inspection baseline on raw original VS Label Refiner boxes only (no RECLAIM candidates, no neural/logistic ranking, no proposals).",
        },
        "matched_triplets": triplets,
        "arms": summary,
    }
    out = ROOT / "manifests/protocol_arms_v3_2.json"
    raw = (json.dumps(doc, indent=1) + "\n").encode("utf-8")
    out.write_bytes(raw)
    h = hashlib.sha256(raw).hexdigest()
    (ROOT / "manifests/protocol_arms_v3_2.sha256").write_text(f"{h}  protocol_arms_v3_2.json\n")
    print("Wrote", out, "sha256=", h)
    print("ABCCBA schedule:")
    for s in schedule:
        print(f"  [{s['session_order_index']}/6] Half {s['half']} | {s['arm']:24s} | {s['round_id']:20s} | {s['n_tiles']} tiles, {s['n_vehicles_dots']:2d} dots")


if __name__ == "__main__":
    main()
