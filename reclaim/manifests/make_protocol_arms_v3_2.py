#!/usr/bin/env python3
"""Generate the deterministic, stratified, disjoint 3-arm human-feedback timing comparison manifest (v3.2).

Draws 18 comparable tiles strictly from the frozen canonical cowc_feedback_pool (cowc_dev_feedback mosaics only):
  * binary_verification     (6 tiles): binary approve/keep/reject/flag only, geometry editor disabled
  * complete_correction     (6 tiles): complete geometric OBB correction enabled
  * conventional_inspection (6 tiles): raw original VS Label Refiner boxes only, no RECLAIM candidates/ranking

Stratification: balanced across all 4 dev source mosaics (Toronto 03553, Toronto 03559, Selwyn RIGHT 0001,
Selwyn RIGHT 0003) and density strata (sparse/medium/dense) so the 3 disjoint arms are comparable in vehicle
count and domain mix. Randomized arm assignment within each matched triplet (seed 20261217).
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

    # Group eligible cowc_feedback_pool tiles by (mosaic, density_bin), sorted by n_dots for tight triplets
    by_stratum = {}
    for name in sorted(pool):
        t = alloc[name]
        canon.check_session_tile("cowc_feedback_pool", t["name"], t["mosaic"], "cowc_dev_feedback")
        by_stratum.setdefault((t["mosaic"], t["density_bin"]), []).append(t)
    for k in by_stratum:
        by_stratum[k].sort(key=lambda t: (t["n_dots"], t["name"]))

    # Select 6 matched triplets (18 tiles total, 6 per arm) covering all 4 dev mosaics and all 3 density strata:
    #   1. Toronto 03553 dense(>=40)    -> 1 triplet (3 tiles)
    #   2. Toronto 03559 dense(>=40)    -> 1 triplet (3 tiles)
    #   3. Toronto 03553 medium(10-39)  -> 1 triplet (3 tiles)
    #   4. Toronto 03559 medium(10-39)  -> 1 triplet (3 tiles)
    #   5. Selwyn RIGHT 0001 sparse(<10)-> 1 triplet (3 tiles)
    #   6. Selwyn RIGHT 0003 sparse(<10)-> 1 triplet (3 tiles)
    stratum_plan = [
        ("Toronto_ISPRS_03553", "dense(>=40)"),
        ("Toronto_ISPRS_03559", "dense(>=40)"),
        ("Toronto_ISPRS_03553", "medium(10-39)"),
        ("Toronto_ISPRS_03559", "medium(10-39)"),
        ("Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0001", "sparse(<10)"),
        ("Selwyn_LINZ_Selwyn_BX22_Tile_RIGHT_15cm_0003", "sparse(<10)"),
    ]

    rng = np.random.default_rng(SEED)
    arm_tiles = {a: [] for a in ARMS}
    triplets = []
    used = set()
    for mosaic, dbin in stratum_plan:
        cand = [t for t in by_stratum[(mosaic, dbin)] if t["name"] not in used]
        assert len(cand) >= 3, f"not enough tiles in {(mosaic, dbin)}"
        # Pick the 3 most closely matched tiles around the stratum median vehicle count
        mid = len(cand) // 2
        start = max(0, min(mid - 1, len(cand) - 3))
        trip = cand[start:start + 3]
        perm = list(rng.permutation(ARMS))
        t_rec = {"mosaic": mosaic, "density_bin": dbin, "assignment": {}}
        for arm, tile in zip(perm, trip):
            arm_tiles[arm].append(tile["name"])
            used.add(tile["name"])
            t_rec["assignment"][arm] = {"tile": tile["name"], "n_dots": tile["n_dots"]}
        triplets.append(t_rec)

    # Verify strict disjointness and canonical membership
    all_assigned = [x for a in ARMS for x in arm_tiles[a]]
    assert len(all_assigned) == len(set(all_assigned)) == 18
    assert set(all_assigned).issubset(pool)

    summary = {}
    for arm in ARMS:
        ts = [alloc[n] for n in arm_tiles[arm]]
        summary[arm] = {
            "n_tiles": len(ts),
            "n_vehicles_dots": sum(t["n_dots"] for t in ts),
            "mosaics": sorted({t["mosaic"] for t in ts}),
            "density_bins": {b: sum(1 for t in ts if t["density_bin"] == b) for b in ("sparse(<10)", "medium(10-39)", "dense(>=40)")},
            "tiles": sorted(arm_tiles[arm]),
        }

    doc = {
        "version": "v3.2-protocol-arms-1",
        "seed": SEED,
        "canonical_manifest_version": canon.version,
        "canonical_manifest_sha256": canon.sha256,
        "source_bucket": "cowc_feedback_pool",
        "source_partition": "cowc_dev_feedback",
        "disjoint_verified": True,
        "n_total_tiles": 18,
        "arm_descriptions": {
            "binary_verification": "Timed binary verification only (approve_candidate / keep_original / reject_candidate / duplicate / not_vehicle / quarantine); manual OBB geometry editor disabled.",
            "complete_correction": "Timed complete geometric correction (full RECLAIM dev_feedback workflow with complete OBB editing).",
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
    for arm in ARMS:
        s = summary[arm]
        print(f"  {arm:24s}: {s['n_tiles']} tiles, {s['n_vehicles_dots']:3d} dots, bins={s['density_bins']}")


if __name__ == "__main__":
    main()
