#!/usr/bin/env python3
"""Build a small staged manifest from a local COWC sample (SMOKE TESTS ONLY).

v3.1 ([t655u]): this script was the root cause of the Selwyn LEFT 0004 discrepancy - it assigned buckets by CITY, so a
held-out Selwyn LEFT 0004 tile landed in cowc_feedback_pool in the box smoke-test GUI. Buckets are now assigned per
SOURCE MOSAIC from the canonical partition manifest (partitions.py); unknown / sealed / pending tiles fail closed.
The output can NOT be loaded by the GUI (AgentV3 reads only the canonical manifest); it is only for injected test tiles.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from staging.stage_cowc_v3 import tile_objects, read_dots, read_obbs, parse_name, png_size, density_bin
from partitions import load_canonical

def build(points_root, lr_labels, out, buckets=None):
    canon = load_canonical()
    buckets = buckets or [b for b in canon.buckets if not b.startswith("eagle_")]
    pr = Path(points_root)
    man = {"smoke_test_only": True, "canonical_sha256": canon.sha256, "allocation": {b: [] for b in buckets}, "allocated_tiles": {}}
    for lp in sorted((pr / "labels").glob("*.txt")):
        city, mosaic, px, py = parse_name(lp.stem); ip = pr / "images" / (lp.stem + ".png"); w, h = png_size(ip)
        part = canon.partition_of(mosaic)
        dots = read_dots(lp, w, h); obbs = read_obbs(Path(lr_labels) / lp.name, w, h) or []
        objs, *_ = tile_objects(dots, obbs)
        man["allocated_tiles"][lp.stem] = {"name": lp.stem, "city": city, "mosaic": mosaic, "partition": part, "w": w, "h": h, "img": str(ip.resolve()),
                                           "density_bin": density_bin(len(dots)), "objects": objs, "n_dots": len(dots)}
        for b in buckets:
            if part in canon.bucket(b)["allowed_partitions"] and b != "iaa_repeat":
                man["allocation"][b].append(lp.stem)
    Path(out).write_text(json.dumps(man))
    return man

if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
