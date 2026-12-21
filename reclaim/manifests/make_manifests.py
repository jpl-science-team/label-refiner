#!/usr/bin/env python3
"""Freeze source-image-level RECLAIM pools (run once; output is committed and hashed)."""
import json, sys, time, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reclaim_io import load_pool_tiles, sha256_file

POOLS = {
  "A_agent_feedback": {
    "purpose": "Agent development + (simulated or real) human feedback. The agent may learn from these.",
    "datasets": ["eagle25"],
    "source_images": ["2012-04-26-Muenchen-Tunnel_4K0G0100.JPG", "2012-04-26-Muenchen-Tunnel_4K0G0080.JPG"],
    "caveat": "Both photos come from the same 2012-04-26 Muenchen-Tunnel flight; they are distinct source images but NOT an independent location/campaign. Cross-image transfer inside Pool A is therefore weak evidence."},
  "B_independent_validation": {
    "purpose": "Independent annotation validation. Never queried, never used for policy updates.",
    "datasets": ["eagle25"],
    "source_images": ["2008-11-28-Muenchen-Verkehr-mitte-yp3x0909.jpg"],
    "caveat": "Different campaign and date (2008-11-28) from Pool A; only 67 human-referenced vehicles, so confidence intervals are wide."},
  "C_downstream_detector_dev": {
    "purpose": "Downstream detector development evaluation (Phase II, planned). The agent never learns from it. Baseline refiner statistics are reported for it only.",
    "datasets": ["cowc15", "cowc30", "cowc60"],
    "source_images": ["COWC_Vaihingen_ISPRS"],
    "caveat": "COWC has only centre points; the OBBs in tiles.json are pseudo-labels, NOT human geometry, so no annotation-quality claims are made on Pool C."},
  "D_sealed_final_test": {
    "purpose": "SEALED / EXCLUDED. Never read, listed only by reference.",
    "datasets": [],
    "source_images": [],
    "members_by_reference": ["COWC sealed test scenes: Potsdam, Columbus (not on the box; never accessed)",
                              "EAGLE final_test partition: /workspace/eagle-audit/manifests/optional_final_test.csv (237 image names; images never opened by RECLAIM)",
                              "All other EAGLE images outside the 3-image authorized dev subset"]}
}

def main():
    tiles = load_pool_tiles()
    out = {"version": "pools_v1", "frozen_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "split_unit": "source image (EAGLE photo / COWC mosaic); no tile of one source image appears in two pools",
           "pools": POOLS, "tiles": []}
    for t in tiles:
        pool = None
        for k, v in POOLS.items():
            if t["source_image"] in v["source_images"] and t["ds"] in v["datasets"]:
                pool = k
        assert pool is not None, t["tile_id"]
        out["tiles"].append({"tile_id": t["tile_id"], "pool": pool, "ds": t["ds"], "source_image": t["source_image"],
                             "img": t["img"], "img_sha256": sha256_file(t["img"]), "n_points": len(t["points"]),
                             "n_reference_obb": len(t["gt"]), "reference_kind": t["reference_kind"], "gsd_cm": t["gsd_cm"]})
    # disjointness check
    seen = {}
    for r in out["tiles"]:
        seen.setdefault(r["source_image"], set()).add(r["pool"])
    assert all(len(v) == 1 for v in seen.values()), seen
    out["counts"] = {k: {"tiles": sum(r["pool"] == k for r in out["tiles"]),
                         "points": sum(r["n_points"] for r in out["tiles"] if r["pool"] == k)} for k in POOLS}
    p = ROOT / "manifests" / "pools_v1.json"
    p.write_text(json.dumps(out, indent=1))
    (ROOT / "manifests" / "pools_v1.sha256").write_text(sha256_file(p) + "  pools_v1.json\n")
    print(json.dumps(out["counts"]))

if __name__ == "__main__":
    main()
