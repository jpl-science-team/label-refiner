#!/usr/bin/env python3
"""RECLAIM v2 Step 3: acquisition comparison (pre-registered). SIMULATED corrections on EAGLE LOSO eval images.
Shared estimates for every strategy: f_i = 1 - P_hat(success | keep_original), p_best = max_a P_hat(success | a)
from each fold's neural ranker (seed 0). Unqueried objects keep the ORIGINAL Label Refiner box."""
import hashlib, json, math, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.metrics import poly_iou
from agent.verification.acquisition import recovery_aware_scores, uncertainty_scores, random_scores, rhat
from agent.verification.acquisition_v2 import recovery_deficit_scores, tile_completion_scores
from agent.learning.procedures import kmeans, assign

PRE_P = ROOT / "experiments/v2/prereg_reclaim_v2.json"
assert hashlib.sha256(PRE_P.read_bytes()).hexdigest() == (ROOT / "experiments/v2/prereg_reclaim_v2.sha256").read_text().split()[0]
TAU = 0.70
D = pickle.load(open(ROOT / "experiments/cache/candidates_v2_eagle25.pkl", "rb")); OBJS = D["objs"]
ORACLE = json.load(open(ROOT / "experiments/cache/oracle_reference_v2_SIMULATION_ONLY.json"))
PRED = pickle.load(open(ROOT / "experiments/cache/v2_fold_predictions.pkl", "rb"))
ACTIONS = list(OBJS[0]["candidates"].keys()); KO = ACTIONS.index("keep_original")
FOLDS = json.loads((ROOT / "manifests/pools_v2.json").read_text())["partitions_v2"]["eagle_loso"]["folds"]
BYID = {o["id"]: o for o in OBJS}

def build(fold):
    held = fold["eval_source_image"]; p = PRED[fold["fold"]]
    dev = [o for o in OBJS if o["source_image"] != held]
    X = np.array([o["x"] for o in dev]); mu, sd = X.mean(0), X.std(0) + 1e-6
    C, _ = kmeans((X - mu) / sd, k=6, seed=0)
    recs = []
    for oid in p["eval_ids"]:
        o = BYID[oid]; ps = np.array(p["p_success_seed0"][oid]); sc = np.array(p["score_seed0"][oid])
        q = [poly_iou(o["candidates"][a]["obb"], ORACLE[oid]) for a in ACTIONS]
        top = int(np.argmax(sc))
        cost = 1.0 if (q[top] >= TAU or q[KO] >= TAU) else 4.0
        recs.append({"id": oid, "image": o["tile_id"], "f": float(1 - ps[KO]), "p_best": float(ps.max()), "x": np.array(o["x"]),
                     "cluster": int(assign(C, ((np.array(o["x"]) - mu) / sd)[None])[0]), "compute_cost": 1.0,
                     "correct0": q[KO] >= TAU, "true_cost": cost, "verified": False})
    for r in recs:
        r["w_image"] = sum(1 for x in recs if x["image"] == r["image"])
    return recs

def simulate(recs, strategy, seed=0):
    recs = [dict(r, verified=False) for r in recs]
    rng = np.random.default_rng(seed)
    tiles = sorted({r["image"] for r in recs})
    def state():
        bad = sum(1 for r in recs if not r["verified"] and not r["correct0"])
        comp = sum(all(r["verified"] or r["correct0"] for r in recs if r["image"] == t) for t in tiles)
        return bad, comp
    cost = 0.0; curve = [(0.0,) + state()]; zero_imm = 0; n_q = 0
    while any(not r["verified"] for r in recs):
        if strategy == "recovery_deficit":
            s = recovery_deficit_scores(recs)
        elif strategy == "union_bound_v1":
            s = recovery_aware_scores(recs)
        elif strategy == "uncertainty":
            s = {r["id"]: r["f"] * (1 - r["f"]) for r in recs if not r["verified"]}
        elif strategy == "random":
            s = random_scores(recs, rng)
        elif strategy == "tile_completion":
            s = tile_completion_scores(recs)
        qid = max(s, key=lambda k: (s[k], k))
        r = next(x for x in recs if x["id"] == qid)
        if strategy == "union_bound_v1":
            same = [x for x in recs if x["image"] == r["image"] and not x["verified"]]
            imm = rhat([x["f"] for x in same if x["id"] != qid]) - rhat([x["f"] for x in same])
            zero_imm += imm <= 1e-12
        n_q += 1
        r["verified"] = True; cost += r["true_cost"]
        curve.append((cost,) + state())
    return curve, (zero_imm / n_q if strategy == "union_bound_v1" else None)

def auc(curve, idx, B, base, top):
    """normalized area of (value - base) over cost [0, B] (step function), divided by B*(top-base)."""
    if top == base:
        return 1.0
    a = 0.0
    for (c0, *v0), (c1, *_v1) in zip(curve[:-1], curve[1:]):
        a += (min(c1, B) - min(c0, B)) * (v0[idx - 1] if idx else 0)
    return a

def metrics(curve, recs):
    B = sum(r["true_cost"] for r in recs)
    e0 = curve[0][1]; t0 = curve[0][2]; tN = curve[-1][2]
    fixed = [(c, e0 - b, comp - t0) for c, b, comp in curve]
    def area(k, top):
        if top == 0:
            return 1.0
        a = 0.0
        for (c0, *v0), (c1, *_) in zip(fixed[:-1], fixed[1:]):
            a += (min(c1, B) - min(c0, B)) * v0[k]
        return a / (B * top)
    def at(frac, k):
        v = 0
        for c, *vals in fixed:
            if c <= frac * B:
                v = vals[k]
        return v
    return {"budget_total": B, "errors_initial": e0, "tiles_complete_initial": t0, "tiles_total_recoverable": tN - t0,
            "auc_errors_fixed": area(0, e0), "auc_tiles_recovered": area(1, tN - t0),
            "errors_fixed_at_25pct": at(0.25, 0), "errors_fixed_at_50pct": at(0.5, 0),
            "tiles_recovered_at_25pct": at(0.25, 1), "tiles_recovered_at_50pct": at(0.5, 1)}

def main():
    STR = ["recovery_deficit", "union_bound_v1", "random", "uncertainty", "tile_completion"]
    res = {"FEEDBACK_KIND": "SIMULATED corrections (EAGLE human OBBs)", "freshness": "re-used source images (see pools_v2.json)", "per_fold": {}, "pooled": {}}
    allrecs = []
    for f in FOLDS:
        recs = build(f); allrecs += recs
        tiles = defaultdict(list)
        for r in recs:
            tiles[r["image"]].append(r["f"])
        dense = {"tiles": len(tiles), "union_bound_Rhat_zero_at_start": sum(rhat(v) == 0 for v in tiles.values()),
                 "mean_expected_errors_per_tile": float(np.mean([sum(v) for v in tiles.values()])), "objects": len(recs)}
        res["per_fold"][f["fold"]] = {"dense_tile_stats": dense, "strategies": {}}
        for s in STR:
            seeds = range(20) if s == "random" else [0]
            ms = []; zi = []
            for sd in seeds:
                cv, z = simulate(recs, s, sd); ms.append(metrics(cv, recs)); zi.append(z)
            m = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}
            if s == "union_bound_v1":
                m["frac_queries_zero_immediate_term"] = float(zi[0])
            res["per_fold"][f["fold"]]["strategies"][s] = m
        print(f["fold"], json.dumps({s: round(v["auc_tiles_recovered"], 3) for s, v in res["per_fold"][f["fold"]]["strategies"].items()}), flush=True)
    tiles = defaultdict(list)
    for r in allrecs:
        tiles[r["image"]].append(r["f"])
    res["pooled_dense_tile_stats"] = {"tiles": len(tiles), "union_bound_Rhat_zero_at_start": int(sum(rhat(v) == 0 for v in tiles.values())),
                                      "objects": len(allrecs), "f_mean": float(np.mean([r["f"] for r in allrecs])),
                                      "f_auc_vs_true_incorrect": None}
    # how good is f at flagging incorrect original boxes (AUROC)
    y = np.array([not r["correct0"] for r in allrecs]); fs = np.array([r["f"] for r in allrecs])
    pos, neg = fs[y], fs[~y]
    res["pooled_dense_tile_stats"]["f_auc_vs_true_incorrect"] = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else None
    for s in STR:
        seeds = range(20) if s == "random" else [0]
        ms = []; zi = []
        for sd in seeds:
            cv, z = simulate(allrecs, s, sd); ms.append(metrics(cv, allrecs)); zi.append(z)
            if s != "random":
                res.setdefault("curves_pooled", {})[s] = cv
        m = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}
        if s == "union_bound_v1":
            m["frac_queries_zero_immediate_term"] = float(zi[0])
        if s == "random":
            m["sd_auc_tiles_recovered"] = float(np.std([x["auc_tiles_recovered"] for x in ms]))
        res["pooled"][s] = m
    rd, ub = res["pooled"]["recovery_deficit"], res["pooled"]["union_bound_v1"]
    res["criteria"] = {"R6_acquisition": {"auc_tiles_ratio_rd_over_ub": rd["auc_tiles_recovered"] / max(ub["auc_tiles_recovered"], 1e-9),
                                          "auc_errors_rd_minus_ub": rd["auc_errors_fixed"] - ub["auc_errors_fixed"],
                                          "pass": bool(rd["auc_tiles_recovered"] >= 1.05 * ub["auc_tiles_recovered"] and rd["auc_errors_fixed"] >= ub["auc_errors_fixed"]),
                                          "rd_ge_others_tiles_auc": {s: bool(rd["auc_tiles_recovered"] >= res["pooled"][s]["auc_tiles_recovered"]) for s in ("random", "uncertainty", "tile_completion")}}}
    json.dump(res, open(ROOT / "experiments/results_v2/acquisition_v2.json", "w"), indent=1, default=float)
    print(json.dumps({s: {k: round(v, 3) for k, v in m.items()} for s, m in res["pooled"].items()}, indent=0))
    print(json.dumps(res["criteria"], indent=1), json.dumps(res["pooled_dense_tile_stats"]))

if __name__ == "__main__":
    main()
