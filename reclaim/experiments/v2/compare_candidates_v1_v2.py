#!/usr/bin/env python3
"""Before/after impact of the v2 fixes (SAM RGB + PCA pixel convention) on every procedure: v1 cache (BGR-as-is,
legacy +1 px PCA) vs v2 cache, same 462 EAGLE vehicles, exact polygon IoU vs the human OBB."""
import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.metrics import poly_iou
v1 = pickle.load(open(ROOT / "experiments/cache/candidates_eagle25.pkl", "rb"))
v2 = pickle.load(open(ROOT / "experiments/cache/candidates_v2_eagle25.pkl", "rb"))["objs"]
O1 = json.load(open(ROOT / "experiments/cache/oracle_reference_SIMULATION_ONLY.json"))
O2 = json.load(open(ROOT / "experiments/cache/oracle_reference_v2_SIMULATION_ONLY.json"))
b1 = {o["id"]: o for o in v1}
ids = [o["id"] for o in v2 if o["id"] in b1]
out = {"n": len(ids), "procedures": {}}
for a in v2[0]["candidates"]:
    q1 = np.array([poly_iou(b1[i]["candidates"][a]["obb"], O1[i]) for i in ids])
    q2 = np.array([poly_iou(next(o for o in v2 if o["id"] == i)["candidates"][a]["obb"], O2[i]) for i in ids])
    out["procedures"][a] = {"v1_mean_iou": float(q1.mean()), "v2_mean_iou": float(q2.mean()), "v1_ge_0.7": float((q1 >= 0.7).mean()),
                            "v2_ge_0.7": float((q2 >= 0.7).mean())}
def orc(objs, O, ids):
    m = {o["id"]: o for o in objs}
    return np.array([max(poly_iou(c["obb"], O[i]) for c in m[i]["candidates"].values()) for i in ids])
o1, o2 = orc(v1, O1, ids), orc(v2, O2, ids)
out["oracle_best_of_K"] = {"v1_mean_iou": float(o1.mean()), "v2_mean_iou": float(o2.mean()), "v1_ge_0.7": float((o1 >= 0.7).mean()), "v2_ge_0.7": float((o2 >= 0.7).mean())}
json.dump(out, open(ROOT / "experiments/results_v2/candidates_v1_vs_v2.json", "w"), indent=1)
for a, r in out["procedures"].items():
    print(f"{a:34s} {r['v1_mean_iou']:.3f} -> {r['v2_mean_iou']:.3f}   {r['v1_ge_0.7']:.3f} -> {r['v2_ge_0.7']:.3f}")
print("oracle", json.dumps(out["oracle_best_of_K"]))
