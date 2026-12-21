#!/usr/bin/env python3
"""RECLAIM v2 Step 4: candidate ranking on IDENTICAL candidates, EAGLE LOSO source-image folds (pre-registered in
experiments/v2/prereg_reclaim_v2.json). SIMULATED corrections (complete EAGLE human OBBs)."""
import hashlib, json, math, pickle, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
torch.set_num_threads(8)
from evaluation.metrics import poly_iou
from agent.policy.repair_effectiveness import RepairEffectivenessModel
from agent.policy.neural_ranker import NeuralRanker
from agent.diagnosis.candidate_diagnostics import DIAG_NAMES, stateless_diagnostic_scores

PRE_P = ROOT / "experiments/v2/prereg_reclaim_v2.json"
assert hashlib.sha256(PRE_P.read_bytes()).hexdigest() == (ROOT / "experiments/v2/prereg_reclaim_v2.sha256").read_text().split()[0], "pre-registration changed"
PRE = json.loads(PRE_P.read_text())
TAU = PRE["tau"]; SEEDS = [0, 1, 2, 3, 4]
RULES = {"Shadow inclusion": "shadow_exclusion_refit", "Segmentation leakage": "sam_negative_flanks",
         "Intensity clipping": "lr_two_pass@gamma_correction", "Low local contrast": "lr_two_pass@clahe",
         "Dense crowding": "sam_negative_flanks", "Orientation error": "sam_alt_axis_points",
         "Width/length underestimation": "size_prior_clamp", "None suspected": "keep_original"}

D = pickle.load(open(ROOT / "experiments/cache/candidates_v2_eagle25.pkl", "rb"))
META, OBJS = D["meta"], D["objs"]
ORACLE = json.load(open(ROOT / "experiments/cache/oracle_reference_v2_SIMULATION_ONLY.json"))
ACTIONS = list(OBJS[0]["candidates"].keys()); K = len(ACTIONS)
Q = {o["id"]: np.array([poly_iou(o["candidates"][a]["obb"], ORACLE[o["id"]]) for a in ACTIONS]) for o in OBJS}
FOLDS = json.loads((ROOT / "manifests/pools_v2.json").read_text())["partitions_v2"]["eagle_loso"]["folds"]

def diag_mat(o):
    return np.array([[o["candidates"][a]["diag"][n] for n in DIAG_NAMES] for a in ACTIONS], float)

def features(o, use_diag=True):
    oh = np.eye(K); x = np.tile(np.array(o["x"], float), (K, 1))
    if not use_diag:
        return np.hstack([oh, x])
    Dm = diag_mat(o)
    return np.hstack([Dm, Dm - Dm.mean(0, keepdims=True), oh, x])

def consensus(o):
    ob = [o["candidates"][a]["obb"] for a in ACTIONS]
    return np.array([np.mean([poly_iou(ob[i], ob[j]) for j in range(K) if j != i]) for i in range(K)])
CONS = {o["id"]: consensus(o) for o in OBJS}

def ndcg(scores, gains, k):
    order = np.argsort(-scores)[:k]; ideal = np.sort(gains)[::-1][:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    idcg = (ideal * disc[:len(ideal)]).sum()
    return float((gains[order] * disc[:len(order)]).sum() / idcg) if idcg > 0 else 1.0

def pairwise_acc(scores, gains, margin=0.05):
    ok = n = 0
    for i in range(K):
        for j in range(i + 1, K):
            if abs(gains[i] - gains[j]) >= margin:
                n += 1; ok += (scores[i] - scores[j]) * (gains[i] - gains[j]) > 0
    return ok, n

def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y); e = 0.0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins if b < bins - 1 else p <= 1)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)

# ---------------- selectors (each returns per-candidate scores for one object) -------------------------
def train_logistic(dev, use_diag=False, stats=None):
    nf = 17 + (len(DIAG_NAMES) if use_diag else 0)
    m = RepairEffectivenessModel(ACTIONS, nf, tau=TAU)
    for o in dev:
        if not use_diag:
            m.add_full_vector(o["x"], dict(zip(ACTIONS, Q[o["id"]])))
        else:
            Dz = (diag_mat(o) - stats[0]) / stats[1]
            for k, a in enumerate(ACTIONS):
                m.add_partial(np.concatenate([o["x"], Dz[k]]), a, Q[o["id"]][k] >= TAU)
    m.fit(); return m

def logistic_scores(m, o, use_diag=False, stats=None):
    if not use_diag:
        p = m.predict_all(o["x"]); return np.array([p[a] for a in ACTIONS])
    Dz = (diag_mat(o) - stats[0]) / stats[1]
    return np.array([m.predict(np.concatenate([o["x"], Dz[k]]), a) for k, a in enumerate(ACTIONS)])

def pick(scores, o):
    """argmax with v1 tie-break (consensus)."""
    s = np.round(scores, 6); best = s.max()
    cand = [k for k in range(K) if s[k] == best]
    return max(cand, key=lambda k: CONS[o["id"]][k])

def run_fold(fold, n_train=None, draw=0, variants=("all",)):
    held = fold["eval_source_image"]
    dev = [o for o in OBJS if o["source_image"] != held]; ev = [o for o in OBJS if o["source_image"] == held]
    if n_train is not None and n_train < len(dev):
        rng = np.random.default_rng(1000 + draw); dev = [dev[i] for i in sorted(rng.choice(len(dev), n_train, replace=False))]
    out = {"choice": defaultdict(dict), "scores": defaultdict(dict), "probs": {}, "iou_hat": {}, "time": {}}
    allv = "all" in variants
    if allv:
        out["choice"]["B0_keep_original"] = {o["id"]: ACTIONS.index("keep_original") for o in ev}
        dev_mean = np.mean([Q[o["id"]] for o in dev], 0); dev_succ = np.mean([Q[o["id"]] >= TAU for o in dev], 0)
        best_fixed = max(range(K), key=lambda k: (dev_mean[k], dev_succ[k]))
        out["static_best_fixed_action"] = ACTIONS[best_fixed]
        out["choice"]["static_best_fixed"] = {o["id"]: best_fixed for o in ev}
        out["choice"]["static_rules_v1"] = {o["id"]: ACTIONS.index(RULES.get(o["diagnosis"]["suspected_failure"], "keep_original")) for o in ev}
        for o in ev:
            out["scores"]["stateless_consensus_v1"][o["id"]] = CONS[o["id"]]
            sd = stateless_diagnostic_scores({a: o["candidates"][a]["diag"] for a in ACTIONS})
            out["scores"]["stateless_diagnostics"][o["id"]] = np.array([sd[a] for a in ACTIONS])
            out["scores"]["oracle"][o["id"]] = Q[o["id"]]
    if allv or "logistic" in variants:
        t0 = time.time(); m = train_logistic(dev); out["time"]["logistic_per_procedure_v1_train_s"] = time.time() - t0
        for o in ev:
            out["scores"]["logistic_per_procedure_v1"][o["id"]] = logistic_scores(m, o)
    if allv:
        Dd = np.vstack([diag_mat(o) for o in dev]); st = (Dd.mean(0), Dd.std(0) + 1e-6)
        t0 = time.time(); m2 = train_logistic(dev, True, st); out["time"]["logistic_plus_diag_train_s"] = time.time() - t0
        for o in ev:
            out["scores"]["logistic_per_procedure_plus_diag"][o["id"]] = logistic_scores(m2, o, True, st)
    nvars = [("neural_ranker", True, 0.5)] + ([("neural_no_aux", True, 0.0), ("neural_no_diag", False, 0.5)] if allv else [])
    if not allv and "neural" not in variants:
        nvars = []
    seeds = SEEDS if allv else [draw]
    for name, use_diag, w in nvars:
        Fs = np.stack([features(o, use_diag) for o in dev]); Ys = np.stack([Q[o["id"]] for o in dev])
        for s in seeds:
            t0 = time.time(); nr = NeuralRanker(w_iou=w, w_succ=w, seed=s).fit(Fs, Ys); tt = time.time() - t0
            out["time"].setdefault(f"{name}_train_s", []).append(tt)
            t1 = time.time()
            for o in ev:
                sc, ih, ps = nr.predict(features(o, use_diag))
                out["scores"][f"{name}#s{s}"][o["id"]] = sc
                if name == "neural_ranker":
                    out["probs"].setdefault(s, {})[o["id"]] = ps; out["iou_hat"].setdefault(s, {})[o["id"]] = ih
            out["time"].setdefault(f"{name}_infer_ms_per_obj", []).append(1000 * (time.time() - t1) / max(1, len(ev)))
    for meth, d in list(out["scores"].items()):
        out["choice"][meth] = {oid: pick(sc, next(o for o in ev if o["id"] == oid)) if meth.startswith(("logistic", "stateless")) else int(np.argmax(sc)) for oid, sc in d.items()}
    return out, ev

def summarize(choice, objs):
    q = np.array([Q[o["id"]][choice[o["id"]]] for o in objs])
    tiles = defaultdict(list)
    for o, v in zip(objs, q):
        tiles[o["tile_id"]].append(v)
    return {"n": len(q), "mean_iou": float(q.mean()), "ge_0.5": float((q >= 0.5).mean()), "ge_0.7": float((q >= 0.7).mean()),
            "tiles_all_ge_0.7": int(sum(all(v >= 0.7 for v in vs) for vs in tiles.values())), "n_tiles": len(tiles)}

def tile_boot(diff_by_obj, objs, n=2000):
    tiles = defaultdict(list)
    for o in objs:
        tiles[o["tile_id"]].append(diff_by_obj[o["id"]])
    keys = list(tiles); rng = np.random.default_rng(0); vals = []
    for _ in range(n):
        s = rng.choice(len(keys), len(keys), replace=True)
        num = sum(sum(tiles[keys[i]]) for i in s); den = sum(len(tiles[keys[i]]) for i in s)
        vals.append(num / den)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def main():
    t_all = time.time()
    res = {"FEEDBACK_KIND": PRE["feedback_kind"], "freshness": PRE["data"]["freshness"], "actions": ACTIONS, "candidate_meta": META,
           "folds": {}, "pooled": {}}
    pooled_choice = defaultdict(dict); pooled_scores = defaultdict(dict); fold_objs = {}; probs = defaultdict(dict); ihat = defaultdict(dict)
    times = defaultdict(list); fold_preds = {}
    for f in FOLDS:
        out, ev = run_fold(f)
        fold_objs[f["fold"]] = ev
        res["folds"][f["fold"]] = {"eval_source_image": f["eval_source_image"], "n_eval": len(ev), "static_best_fixed_action": out["static_best_fixed_action"], "methods": {}}
        for meth, ch in out["choice"].items():
            pooled_choice[meth].update(ch)
        for meth, sc in out["scores"].items():
            pooled_scores[meth].update(sc)
        for s, d in out["probs"].items():
            probs[s].update(d)
        for s, d in out["iou_hat"].items():
            ihat[s].update(d)
        for k, v in out["time"].items():
            times[k] += v if isinstance(v, list) else [v]
        fold_preds[f["fold"]] = {"eval_ids": [o["id"] for o in ev], "p_success_seed0": {k: v.tolist() for k, v in out["probs"][0].items()},
                                 "score_seed0": {k: v.tolist() for k, v in out["scores"]["neural_ranker#s0"].items()}}
        print("fold", f["fold"], "done", round(time.time() - t_all), flush=True)
    objs = [o for f in FOLDS for o in fold_objs[f["fold"]]]
    # seed-averaged neural methods
    base_methods = sorted({m.split("#")[0] for m in pooled_choice})
    per_obj_iou = {}
    for m in base_methods:
        keys = [k for k in pooled_choice if k.split("#")[0] == m]
        per_obj_iou[m] = {o["id"]: float(np.mean([Q[o["id"]][pooled_choice[k][o["id"]]] for k in keys])) for o in objs}
        seed_summ = [summarize(pooled_choice[k], objs) for k in keys]
        r = {kk: float(np.mean([s[kk] for s in seed_summ])) for kk in ("mean_iou", "ge_0.5", "ge_0.7", "tiles_all_ge_0.7")}
        if len(keys) > 1:
            r.update({kk + "_sd_over_seeds": float(np.std([s[kk] for s in seed_summ])) for kk in ("mean_iou", "ge_0.7")})
        r["n"] = len(objs); r["n_tiles"] = seed_summ[0]["n_tiles"]
        # ranking quality (scorers only)
        skeys = [k for k in pooled_scores if k.split("#")[0] == m]
        if skeys:
            pa = [pairwise_acc(pooled_scores[k][o["id"]], Q[o["id"]]) for k in skeys for o in objs]
            r["pairwise_acc"] = float(sum(a for a, _ in pa) / max(1, sum(n for _, n in pa)))
            r["ndcg@1"] = float(np.mean([ndcg(pooled_scores[k][o["id"]], Q[o["id"]], 1) for k in skeys for o in objs]))
            r["ndcg@12"] = float(np.mean([ndcg(pooled_scores[k][o["id"]], Q[o["id"]], K) for k in skeys for o in objs]))
        res["pooled"][m] = r
        for f in FOLDS:
            ids = {o["id"] for o in fold_objs[f["fold"]]}
            fo = [o for o in objs if o["id"] in ids]
            ss = [summarize(pooled_choice[k], fo) for k in keys]
            res["folds"][f["fold"]]["methods"][m] = {kk: float(np.mean([s[kk] for s in ss])) for kk in ("mean_iou", "ge_0.7", "tiles_all_ge_0.7")}
    b0, orc = res["pooled"]["B0_keep_original"], res["pooled"]["oracle"]
    for m, r in res["pooled"].items():
        r["headroom_mean_iou"] = (r["mean_iou"] - b0["mean_iou"]) / (orc["mean_iou"] - b0["mean_iou"])
        r["headroom_ge_0.7"] = (r["ge_0.7"] - b0["ge_0.7"]) / (orc["ge_0.7"] - b0["ge_0.7"])
    # calibration of the auxiliary success / IoU heads (pooled over seeds and candidates)
    P = np.concatenate([np.concatenate([probs[s][o["id"]] for o in objs]) for s in SEEDS])
    Y = np.concatenate([np.concatenate([(Q[o["id"]] >= TAU).astype(float) for o in objs]) for s in SEEDS])
    IH = np.concatenate([np.concatenate([ihat[s][o["id"]] for o in objs]) for s in SEEDS])
    YI = np.concatenate([np.concatenate([Q[o["id"]] for o in objs]) for s in SEEDS])
    res["calibration_neural_aux"] = {"success_ece": ece(P, Y), "success_brier": float(np.mean((P - Y) ** 2)), "base_rate": float(Y.mean()),
                                     "iou_mae": float(np.mean(np.abs(IH - YI))), "iou_corr": float(np.corrcoef(IH, YI)[0, 1])}
    LP = np.concatenate([1 / (1 + np.exp(-0)) * 0 + pooled_scores["logistic_per_procedure_v1"][o["id"]] for o in objs])
    LY = np.concatenate([(Q[o["id"]] >= TAU).astype(float) for o in objs])
    res["calibration_logistic_v1"] = {"success_ece": ece(LP, LY), "success_brier": float(np.mean((LP - LY) ** 2))}
    # comparisons (pre-registered R1-R5)
    comparators = ["static_best_fixed", "static_rules_v1", "stateless_consensus_v1", "stateless_diagnostics", "logistic_per_procedure_v1", "logistic_per_procedure_plus_diag"]
    best = max(comparators, key=lambda m: res["pooled"][m]["mean_iou"])
    nr = res["pooled"]["neural_ranker"]; bc = res["pooled"][best]
    diffs = {}
    for c in comparators + ["B0_keep_original", "neural_no_aux", "neural_no_diag"]:
        d = {o["id"]: per_obj_iou["neural_ranker"][o["id"]] - per_obj_iou[c][o["id"]] for o in objs}
        d7 = {o["id"]: float(np.mean([Q[o["id"]][pooled_choice[k][o["id"]]] >= TAU for k in pooled_choice if k.startswith("neural_ranker#")])) -
                       float(np.mean([Q[o["id"]][pooled_choice[k][o["id"]]] >= TAU for k in pooled_choice if k.split("#")[0] == c])) for o in objs}
        diffs[c] = {"d_mean_iou": float(np.mean(list(d.values()))), "ci95_mean_iou": tile_boot(d, objs),
                    "d_ge_0.7": float(np.mean(list(d7.values()))), "ci95_ge_0.7": tile_boot(d7, objs)}
    res["neural_minus"] = diffs
    folds_won = sum(res["folds"][f["fold"]]["methods"]["neural_ranker"]["mean_iou"] > res["folds"][f["fold"]]["methods"][best]["mean_iou"] for f in FOLDS)
    crit = {
        "best_comparator": best,
        "R1_conversion": {"d_mean_iou": diffs[best]["d_mean_iou"], "d_ge_0.7": diffs[best]["d_ge_0.7"], "ci95": diffs[best]["ci95_mean_iou"],
                          "pass": bool(diffs[best]["d_mean_iou"] >= 0.010 and diffs[best]["d_ge_0.7"] >= 0.020 and diffs[best]["ci95_mean_iou"][0] > 0)},
        "R2_transfer": {"folds_won": int(folds_won), "pass": bool(folds_won >= 2)},
        "R3_headroom": {"headroom_ge_0.7": nr["headroom_ge_0.7"], "pass": bool(nr["headroom_ge_0.7"] >= 0.25)},
        "R4_candidate_diagnostics": {"d_mean_iou_vs_no_diag": diffs["neural_no_diag"]["d_mean_iou"], "pass": bool(diffs["neural_no_diag"]["d_mean_iou"] >= 0.010)},
        "R5_calibration": {"ece": res["calibration_neural_aux"]["success_ece"], "pass": bool(res["calibration_neural_aux"]["success_ece"] <= 0.10)}}
    res["criteria"] = crit
    res["runtime"] = {k: {"mean": float(np.mean(v)), "total": float(np.sum(v))} for k, v in times.items()}
    res["runtime"]["diagnostics_s_per_object"] = META["diag_s_per_object"]
    res["runtime"]["compute_units_per_object"] = {"candidates (shared by ALL methods)": "K=12 procedures; SAM encoder passes amortized per tile/view",
                                                  "candidate_diagnostics": float(0.05 * np.mean([o["diag_sam_decoder_calls"] for o in OBJS])),
                                                  "note": "logistic_v1/static/consensus do not need the diagnostics; neural_ranker, logistic_plus_diag and stateless_diagnostics do (matched among themselves)."}
    # learning curve (simulated feedback amount)
    lc = {}
    for n in (25, 50, 100, 200, None):
        row = {"neural_ranker": [], "logistic_per_procedure_v1": []}
        for draw in range(5):
            ch = defaultdict(dict)
            for f in FOLDS:
                out, ev = run_fold(f, n_train=n, draw=draw, variants=("neural", "logistic"))
                for meth, c in out["choice"].items():
                    ch[meth.split("#")[0]].update(c)
            for meth in row:
                row[meth].append(summarize(ch[meth], objs))
            if n is None:
                break
        lc[str(n or "all")] = {m: {"mean_iou": float(np.mean([s["mean_iou"] for s in v])), "ge_0.7": float(np.mean([s["ge_0.7"] for s in v])), "draws": len(v)} for m, v in row.items()}
        print("lc", n, json.dumps(lc[str(n or "all")]), flush=True)
    res["learning_curve_LOSO_pooled"] = lc
    res["wall_s"] = round(time.time() - t_all, 1)
    (ROOT / "experiments/results_v2").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "experiments/results_v2/ranking_v2.json", "w"), indent=1)
    pickle.dump(fold_preds, open(ROOT / "experiments/cache/v2_fold_predictions.pkl", "wb"))
    print(json.dumps({m: {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for m, r in res["pooled"].items()}, indent=0))
    print(json.dumps(crit, indent=1))

if __name__ == "__main__":
    main()
