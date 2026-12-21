#!/usr/bin/env python3
"""Execute EVERY repair procedure (live: SAM ViT-B + Label Refiner functions + classical tools) once per
Pool A/B vehicle and cache the candidates. Simulated policies then choose among these real candidates,
so every baseline/ablation sees identical tool outputs (fair comparison, no re-execution noise).

Human reference geometry is NOT stored in the candidate cache; it is kept in a separate oracle file
that only the simulated-feedback oracle reads when a query is made."""
import csv, json, math, pickle, sys, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
torch.set_num_threads(8)
from reclaim_io import load_pool_tiles, load_manifest
from agent.tools.segmentation import SamBackend, LabelRefinerAdapter, yolo8_to_obb
from agent.tools.library import ACTIONS, Context, run_action
from agent.tools import geometry as _G
_G.LEGACY_PCA_PLUS_ONE = True  # v1 pinned: legacy +1 px PCA/symmetric extents (see RECLAIM_V2_EVALUATION.md)
from agent.diagnosis.descriptors import diagnose, descriptor_vector
from evaluation.metrics import poly_iou

BASE = ROOT / "datasets/baseline/label_refiner_outputs/eagle25"

def load_baseline(tile, w, h):
    lines = (BASE / "labels" / (tile["tile_id"] + ".txt")).read_text().split("\n")
    obbs = [yolo8_to_obb([float(v) for v in l.split()[1:9]], w, h) for l in lines if l.strip()]
    rep = [r for r in csv.DictReader(open(BASE / "refinement_report.csv")) if r["image"] == tile["tile_id"] + ".png"]
    rep.sort(key=lambda r: int(r["box"]))
    return obbs, rep

def main():
    man = load_manifest()
    pool = {t["tile_id"]: t["pool"] for t in man["tiles"]}
    tiles = [t for t in load_pool_tiles(("eagle25",)) if pool[t["tile_id"]] in ("A_agent_feedback", "B_independent_validation")]
    sam = SamBackend(color="bgr_legacy")  # v1 pinned: reproduces the original BGR-as-is behaviour (see RECLAIM_V2_EVALUATION.md)
    gsd_m = 0.25; car_len = 4.5 / gsd_m
    adapter = LabelRefinerAdapter(sam, car_length_px=21, box_half_px=7, center_on_point=True)
    objs, oracle = [], {}
    t0 = time.time()
    for ti, t in enumerate(tiles):
        img = cv2.imread(t["img"]); h, w = img.shape[:2]
        base, rep = load_baseline(t, w, h)
        assert len(base) == len(t["points"]) == len(rep), (t["tile_id"], len(base), len(t["points"]), len(rep))
        for i, (pt, ob) in enumerate(zip(t["points"], base)):
            src = rep[i]["source"]
            nb_pts = [p for k, p in enumerate(t["points"]) if k != i]
            ctx = Context(t["tile_id"], img, tuple(pt), ob, gsd_m, car_len, [o for k, o in enumerate(base) if k != i], adapter)
            dg = diagnose(img, pt, ob, gsd_m, car_len, nb_pts, src)
            cands = {}
            for a in ACTIONS:
                c = run_action(a, ctx)
                cands[a] = {"obb": [float(v) for v in c.obb], "ok": c.ok, "steps": c.steps, "cost": c.compute_cost}
            oid = f"{t['tile_id']}#{i}"
            objs.append({"id": oid, "tile_id": t["tile_id"], "obj_idx": i, "pool": pool[t["tile_id"]],
                         "source_image": t["source_image"], "point": pt, "original_obb": ob, "baseline_source": src,
                         "low_similarity": int(rep[i]["low_similarity"]), "diagnosis": dg,
                         "x": descriptor_vector(dg["descriptors"]).tolist(), "candidates": cands})
            oracle[oid] = t["gt"][i]
        print(f"[{ti+1}/{len(tiles)}] {t['tile_id']} objs={len(base)} enc_calls={sam.encoder_calls} {time.time()-t0:.0f}s", flush=True)
    out = ROOT / "experiments/cache"; out.mkdir(parents=True, exist_ok=True)
    pickle.dump(objs, open(out / "candidates_eagle25.pkl", "wb"))
    json.dump(oracle, open(out / "oracle_reference_SIMULATION_ONLY.json", "w"))
    print("done", len(objs), f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
