#!/usr/bin/env python3
"""Build a small staged manifest from a local COWC sample (tests / box smoke runs only)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from staging.stage_cowc_v3 import tile_objects, read_dots, read_obbs, parse_name, png_size, density_bin

def build(points_root, lr_labels, out, buckets):
    pr = Path(points_root); man = {"allocation": {b: [] for b in buckets}, "allocated_tiles": {}}
    for lp in sorted((pr / "labels").glob("*.txt")):
        city, mosaic, px, py = parse_name(lp.stem); ip = pr / "images" / (lp.stem + ".png"); w, h = png_size(ip)
        dots = read_dots(lp, w, h); obbs = read_obbs(Path(lr_labels) / lp.name, w, h) or []
        objs, *_ = tile_objects(dots, obbs)
        man["allocated_tiles"][lp.stem] = {"name": lp.stem, "city": city, "mosaic": mosaic, "w": w, "h": h, "img": str(ip.resolve()),
                                           "density_bin": density_bin(len(dots)), "objects": objs, "n_dots": len(dots)}
        for b, cities in buckets.items():
            if city in cities:
                man["allocation"][b].append(lp.stem)
    Path(out).write_text(json.dumps(man))
    return man

if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3], {"cowc_feedback_pool": ["Toronto_ISPRS", "Selwyn_LINZ"], "pilot_usability": ["Selwyn_LINZ"],
                                                  "cowc_reference_utah": ["Utah_AGRC"], "cowc_reference_heldout_dev_mosaics": ["Toronto_ISPRS"], "iaa_repeat": ["Utah_AGRC"]})
