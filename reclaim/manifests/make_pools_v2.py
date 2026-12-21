#!/usr/bin/env python3
"""RECLAIM v2 Step 1: audit of authorized COWC / needs_refinement data on the box + source-image-level v2 partitions.

Writes manifests/pools_v2.json (+ .sha256). pools_v1.json is NOT modified (sealed pool D stays sealed).
Only file NAMES and the already-authorized tiles.json geometry are read; no sealed image is opened.
"""
import hashlib, json, os, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reclaim_io import load_pool_tiles, load_manifest, SEALED_MARKERS

SPLITTER = "scripts/00pure_geographic_splitter.py"   # lab split (read-only reference)
COWC_SPLITS = {"train": ["Toronto_ISPRS", "Selwyn_LINZ", "Utah_AGRC"], "val": ["Vaihingen_ISPRS"],
               "test_SEALED": ["Potsdam_ISPRS", "Columbus_CSUAV_AFRL"]}

def find_names(patterns, roots=("/workspace",)):
    """Name-only search (find -iname); nothing is opened."""
    hits = []
    for r in roots:
        args = ["find", r, "-xdev", "("] + sum([["-iname", p, "-o"] for p in patterns], [])[:-1] + [")", "-not", "-path", "*/.git/*", "-print"]
        out = subprocess.run(args, capture_output=True, text=True).stdout.split("\n")
        hits += [h for h in out if h]
    return sorted(hits)

def main():
    v1 = load_manifest("pools_v1.json")
    pool1 = {t["tile_id"]: t["pool"] for t in v1["tiles"]}
    tiles = load_pool_tiles()
    by_src = defaultdict(lambda: {"tiles": 0, "objects": 0, "ds": set(), "v1_pool": set()})
    for t in tiles:
        if t["tile_id"] not in pool1:
            continue
        s = by_src[(t["ds"], t["source_image"])]
        s["tiles"] += 1; s["objects"] += len(t["points"]); s["ds"].add(t["ds"]); s["v1_pool"].add(pool1[t["tile_id"]])
    catalog = [{"ds": k[0], "source_image": k[1], "tiles": v["tiles"], "objects": v["objects"], "v1_pool": sorted(v["v1_pool"]),
                "geometry": "human_obb" if k[0].startswith("eagle") else "centre points + pseudo-OBB (NOT human geometry)"} for k, v in sorted(by_src.items())]

    sealed_hits = find_names(["*potsdam*", "*columbus*"])
    train_city_hits = find_names(["*toronto*", "*selwyn*", "*utah_agrc*", "*COWC_Points*", "needs_refinement"])
    train_city_hits = [h for h in train_city_hits if "zoneinfo" not in h]
    eagle = [t for t in tiles if t["ds"] == "eagle25" and pool1.get(t["tile_id"]) in ("A_agent_feedback", "B_independent_validation")]
    src_imgs = sorted({t["source_image"] for t in eagle})
    folds = []
    for held in src_imgs:
        ev = [t for t in eagle if t["source_image"] == held]; dv = [t for t in eagle if t["source_image"] != held]
        folds.append({"fold": f"LOSO_hold_{held}", "dev_source_images": sorted({t['source_image'] for t in dv}), "eval_source_image": held,
                      "dev_tiles": len(dv), "dev_objects": sum(len(t["points"]) for t in dv),
                      "eval_tiles": len(ev), "eval_objects": sum(len(t["points"]) for t in ev),
                      "eval_tile_ids": sorted(t["tile_id"] for t in ev),
                      "freshness": ("REUSED: was v1 Pool B (measured in v1 screening). NOT fresh independent validation for the modified method."
                                    if "yp3x0909" in held else
                                    "Was v1 Pool A (agent development). Held out here only for transfer analysis; same 2012-04-26 flight as the other Tunnel image, so transfer evidence is weak.")})
    out = {
        "version": "pools_v2", "frozen_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "supersedes": "nothing - pools_v1.json stays frozen and authoritative for v1 results; pool D stays sealed",
        "split_unit": "source image (EAGLE photo / COWC mosaic); no tile of one source image is in two partitions of a fold",
        "sealed_never_read": {"cowc_test_cities": COWC_SPLITS["test_SEALED"], "eagle": v1["pools"]["D_sealed_final_test"]["members_by_reference"],
                              "name_only_scan_for_potsdam_columbus_on_box": sealed_hits or "none found"},
        "authorized_cowc_split_definition": {"source": SPLITTER, "splits": COWC_SPLITS,
                                             "note": "Label Refiner geographic split: TRAINING cities = Toronto_ISPRS, Selwyn_LINZ, Utah_AGRC; Vaihingen = val; Potsdam/Columbus = sealed test."},
        "on_box_catalog": catalog,
        "on_box_cowc_training_imagery": {"found": train_city_hits or [], "status": "NONE on the box. Only COWC Vaihingen (val city) tiles exist (v1 Pool C, 93 tiles at 15/30/60 cm, centre points only)."},
        "on_box_needs_refinement": {"found": [h for h in train_city_hits if "needs_refinement" in h], "status": "NONE on the box (no needs_refinement folder, log, CSV or JSON). The original workflow (data_exploration/val_yolo_dataset.py, key M) MOVES image+label to <dataset_root>/needs_refinement/<split>/{images,labels}; it writes no log."},
        "staging_plan_missing_from_box": {
            "files_needed_from_MosaGaming (not touched by this run)": [
                r"A:\ISL-Research\label-refiner\datasets\COWC_Points_512\train\{images,labels}  (00pure_geographic_splitter OUTPUT_DIR; Toronto/Selwyn/Utah tiles, YOLO point/placeholder labels)",
                r"<refined COWC training dataset root>\train\{images,labels}  (the refined OBB labels the detectors were trained on; exact root not recorded on the box)",
                r"<same dataset root>\needs_refinement\train\{images,labels}  (tiles Bridgit rejected with val_yolo_dataset.py key M; exact root = whatever folder she selected in that tool)",
                r"the 'refined labels' conversion inputs used for YOLO11n-OBB / O2-RT-DETR training (to confirm the exact training label version)"],
            "how": "Copy to the box (CopyToBox / tar via the user profile, never the C: drive), then run: /workspace/miniforge3/envs/reclaim/bin/python staging/stage_cowc.py --images <dir>/images --labels <dir>/labels --kind needs_refinement|training --name <name>. The stager refuses any Potsdam/Columbus/final_test path, groups tiles by source mosaic, assigns the v2 partition below, and writes datasets/staged/<name>/staged_manifest.json.",
            "proposed_cowc_partitions": {"cowc_dev_feedback": ["Toronto_ISPRS", "Selwyn_LINZ"], "cowc_eval_fresh": ["Utah_AGRC"],
                                         "rule": "city-level (stricter than source-mosaic-level); needs_refinement tiles follow their city; the eval city is never queried for policy/ranker training; complete human-corrected tiles there become the FIRST fresh evaluation.",
                                         "caveat": "COWC has no human OBB geometry, so the eval city needs complete manual correction of whole tiles before any annotation-quality number can be reported."}},
        "eagle_images_that_would_need_explicit_unsealing": {"lists": ["/workspace/eagle-audit/manifests/optional_dev_validation.csv (24 images)", "/workspace/eagle-audit/manifests/optional_dev_calibration.csv (57 images)"],
                                                            "status": "NOT used. pools_v1 pool D seals every EAGLE image outside the 3 authorized dev images; using any of these requires Bridgit's explicit authorization."},
        "partitions_v2": {
            "eagle_loso": {"purpose": "Repair-candidate ranking + acquisition screening with complete human geometry (simulated corrections = EAGLE human OBBs).",
                           "source_images": src_imgs, "folds": folds,
                           "honesty": "Only 3 authorized human-geometry source images exist on the box. Every one was already used in v1 (2 as Pool A, 1 as Pool B). These folds are therefore a RE-USED source-image-level screening, NOT fresh independent validation. Fresh evaluation requires the staged COWC eval city (manual tile corrections) or explicitly unsealed EAGLE images."},
            "primary_dev_eval": {"dev": ["2012-04-26-Muenchen-Tunnel_4K0G0100.JPG", "2012-04-26-Muenchen-Tunnel_4K0G0080.JPG"], "eval": ["2008-11-28-Muenchen-Verkehr-mitte-yp3x0909.jpg"],
                                 "note": "= LOSO fold holding out yp3x0909 (ex-Pool B, REUSED)."},
            "cowc_vaihingen_val": {"purpose": "unchanged v1 Pool C (downstream detector dev). Used here ONLY as a read-only GUI demo (feedback writes disabled).", "tiles": sum(1 for t in tiles if t['ds'].startswith('cowc'))},
            "cowc_staged_pending": "see staging_plan_missing_from_box.proposed_cowc_partitions"},
    }
    p = ROOT / "manifests/pools_v2.json"
    p.write_text(json.dumps(out, indent=1, default=list))
    (ROOT / "manifests/pools_v2.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "  pools_v2.json\n")
    print(json.dumps({"catalog": catalog, "folds": [{k: f[k] for k in ("fold", "dev_tiles", "dev_objects", "eval_tiles", "eval_objects")} for f in folds],
                      "sealed_hits": sealed_hits, "train_hits": train_city_hits}, indent=1, default=list))

if __name__ == "__main__":
    main()
