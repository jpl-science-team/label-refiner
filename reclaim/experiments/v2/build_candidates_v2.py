#!/usr/bin/env python3
"""RECLAIM v2: execute all K=12 procedures (SAM RGB fix, v2 pixel convention) for every authorized EAGLE vehicle
(3 source images, 462 vehicles) and compute candidate-specific diagnostics for every candidate.
Every v2 selector chooses among THESE identical candidates. Human geometry is stored separately
(oracle file, read only by the evaluation / simulated-correction code)."""
import csv, json, pickle, sys, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
torch.set_num_threads(8)
from reclaim_io import load_pool_tiles, load_manifest
from agent.tools import geometry as G
assert G.LEGACY_PCA_PLUS_ONE is False
from agent.tools.segmentation import SamBackend, LabelRefinerAdapter, yolo8_to_obb
from agent.tools.library import ACTIONS, Context, run_action
from agent.diagnosis.descriptors import diagnose, descriptor_vector
from agent.diagnosis.candidate_diagnostics import candidate_diagnostics, TileGradients

BASE = ROOT / "datasets/baseline/label_refiner_outputs/eagle25"

def load_baseline(tile, w, h):
    lines = (BASE / "labels" / (tile["tile_id"] + ".txt")).read_text().split("\n")
    obbs = [yolo8_to_obb([float(v) for v in l.split()[1:9]], w, h) for l in lines if l.strip()]
    rep = [r for r in csv.DictReader(open(BASE / "refinement_report.csv")) if r["image"] == tile["tile_id"] + ".png"]
    rep.sort(key=lambda r: int(r["box"]))
    return obbs, rep

def main():
    v2 = json.loads((ROOT / "manifests/pools_v2.json").read_text())
    srcs = set(v2["partitions_v2"]["eagle_loso"]["source_images"])
    tiles = [t for t in load_pool_tiles(("eagle25",)) if t["source_image"] in srcs]
    smoke = "--smoke" in sys.argv
    if smoke:
        tiles = tiles[:1]
    sam = SamBackend(color="rgb")
    gsd_m = 0.25; car_len = 4.5 / gsd_m
    adapter = LabelRefinerAdapter(sam, car_length_px=21, box_half_px=7, center_on_point=True)
    objs, oracle = [], {}
    t0 = time.time(); t_cand = t_diag = 0.0; n_dec = 0
    for ti, t in enumerate(tiles):
        img = cv2.imread(t["img"]); h, w = img.shape[:2]
        base, rep = load_baseline(t, w, h)
        assert len(base) == len(t["points"]) == len(rep)
        grads = TileGradients(img)
        for i, (pt, ob) in enumerate(zip(t["points"], base)):
            src = rep[i]["source"]
            nb_pts = [p for k, p in enumerate(t["points"]) if k != i]
            nb_obbs = [o for k, o in enumerate(base) if k != i]
            ctx = Context(t["tile_id"], img, tuple(pt), ob, gsd_m, car_len, nb_obbs, adapter)
            dg = diagnose(img, pt, ob, gsd_m, car_len, nb_pts, src)
            a0 = time.time()
            cands = {}
            for a in ACTIONS:
                c = run_action(a, ctx)
                cands[a] = {"obb": [float(v) for v in c.obb], "ok": c.ok, "steps": c.steps, "cost": c.compute_cost}
            a1 = time.time(); t_cand += a1 - a0
            sam.set((t["tile_id"], "original"), img)
            cache = {}
            for a, c in cands.items():
                d, _ = candidate_diagnostics(c["obb"], c["ok"], ob, pt, nb_obbs, nb_pts, gsd_m, car_len, grads, img.shape,
                                             predictor=sam.predictor, sam_cache=cache)
                c["diag"] = d
            n_dec += len(cache); t_diag += time.time() - a1
            oid = f"{t['tile_id']}#{i}"
            objs.append({"id": oid, "tile_id": t["tile_id"], "obj_idx": i, "source_image": t["source_image"], "point": pt,
                         "original_obb": ob, "baseline_source": src, "low_similarity": int(rep[i]["low_similarity"]), "diagnosis": dg,
                         "x": descriptor_vector(dg["descriptors"]).tolist(), "candidates": cands, "n_obj_tile": len(base),
                         "diag_sam_decoder_calls": len(cache)})
            oracle[oid] = t["gt"][i]
        print(f"[{ti+1}/{len(tiles)}] {t['tile_id']} objs={len(base)} enc={sam.encoder_calls} {time.time()-t0:.0f}s", flush=True)
    meta = {"n_objects": len(objs), "n_tiles": len(tiles), "sam_color": sam.color, "encoder_calls": sam.encoder_calls,
            "diag_decoder_calls": n_dec, "wall_s_total": round(time.time() - t0, 1), "wall_s_candidates": round(t_cand, 1),
            "wall_s_diagnostics": round(t_diag, 1), "diag_s_per_object": round(t_diag / len(objs), 4)}
    if smoke:
        o = objs[0]
        for a, cc in o["candidates"].items():
            print(a, [round(v, 1) for v in cc["obb"]], {k: round(v, 3) for k, v in cc["diag"].items()})
        print(json.dumps(meta)); return
    out = ROOT / "experiments/cache"; out.mkdir(parents=True, exist_ok=True)
    pickle.dump({"meta": meta, "objs": objs}, open(out / "candidates_v2_eagle25.pkl", "wb"))
    json.dump(oracle, open(out / "oracle_reference_v2_SIMULATION_ONLY.json", "w"))
    (ROOT / "experiments/results_v2").mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(ROOT / "experiments/results_v2/build_candidates_v2_meta.json", "w"), indent=1)
    print("done", json.dumps(meta))

if __name__ == "__main__":
    main()
