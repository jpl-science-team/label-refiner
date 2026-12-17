#!/usr/bin/env python3
"""SIMULATED-FEEDBACK screening (pre-registered in experiments/prereg_reclaim.json).

All feedback here is SIMULATED: an oracle reveals the EAGLE human OBB for an object only when that
object is queried. Pool B is never queried and never used for updates; it is only measured.
"""
import json, math, pickle, sys, hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.metrics import poly_iou
from agent.policy.repair_effectiveness import RepairEffectivenessModel
from agent.learning.procedures import procedure_table, can_auto_accept, kmeans, assign
from agent.verification.acquisition import recovery_aware_scores, uncertainty_scores, random_scores, rhat

PRE = json.loads((ROOT / "experiments/prereg_reclaim.json").read_text())
assert hashlib.sha256((ROOT / "experiments/prereg_reclaim.json").read_bytes()).hexdigest() == \
    (ROOT / "experiments/prereg_reclaim.sha256").read_text().split()[0], "pre-registration changed"
TAU = PRE["tau_object"]; TAU2 = PRE["tau_recovery_secondary"]
BUDGET, ROUNDS, C_MANUAL = 40.0, 4, 4.0
CFG = json.loads((ROOT / "configs/reclaim_config.json").read_text())
AUTO_T = CFG["agent"]["auto_accept_pred_threshold"]
RULES = {"Shadow inclusion": "shadow_exclusion_refit", "Segmentation leakage": "sam_negative_flanks",
         "Intensity clipping": "lr_two_pass@gamma_correction", "Low local contrast": "lr_two_pass@clahe",
         "Dense crowding": "sam_negative_flanks", "Orientation error": "sam_alt_axis_points",
         "Width/length underestimation": "size_prior_clamp", "None suspected": "keep_original"}

objs = pickle.load(open(ROOT / "experiments/cache/candidates_eagle25.pkl", "rb"))
ORACLE = json.load(open(ROOT / "experiments/cache/oracle_reference_SIMULATION_ONLY.json"))
ACTIONS = list(objs[0]["candidates"].keys())
A = [o for o in objs if o["pool"] == "A_agent_feedback"]
B = [o for o in objs if o["pool"] == "B_independent_validation"]
# measurement-only outcome table (never given to policies except via a query)
Q = {o["id"]: {a: poly_iou(o["candidates"][a]["obb"], ORACLE[o["id"]]) for a in ACTIONS} for o in objs}
XS = {o["id"]: np.array(o["x"]) for o in objs}
mu = np.mean([XS[o["id"]] for o in A], 0); sd = np.std([XS[o["id"]] for o in A], 0) + 1e-6
XN = {k: (v - mu) / sd for k, v in XS.items()}   # standardization fitted on Pool A only
CENT, labA = kmeans(np.array([XN[o["id"]] for o in A]), k=6, seed=0)
CLUSTER = {o["id"]: int(c) for o, c in zip(objs, assign(CENT, np.array([XN[o["id"]] for o in objs])))}

def consensus(o):
    """Stateless self-assessment: candidate with the highest mean IoU to the other candidates."""
    obbs = {a: o["candidates"][a]["obb"] for a in ACTIONS}
    return {a: np.mean([poly_iou(obbs[a], obbs[b]) for b in ACTIONS if b != a]) for a in ACTIONS}
CONS = {o["id"]: consensus(o) for o in objs}

def choose(model, o, variant):
    if variant == "B0":
        return "keep_original", 0.5
    if variant == "B2":
        return RULES.get(o["diagnosis"]["suspected_failure"], "keep_original"), 0.5
    if variant == "B4":
        c = CONS[o["id"]]; a = max(ACTIONS, key=lambda k: c[k]); return a, 0.5
    p = model.predict_all(XN[o["id"]])
    a = max(ACTIONS, key=lambda k: (round(p[k], 6), CONS[o["id"]][k]))
    return a, p[a]

def tiles_of(pool):
    t = defaultdict(list)
    for o in pool:
        t[o["tile_id"]].append(o)
    return t

def evaluate_pool(model, pool, variant, table):
    rows, auto = [], []
    for o in pool:
        a, p = choose(model, o, variant)
        q = Q[o["id"]][a]
        aa = variant in ("B5", "B6", "B7", "B8") and can_auto_accept(table, o["diagnosis"]["suspected_failure"], a, p, AUTO_T)
        if aa:
            auto.append(q)
        rows.append((o, a, q))
    qs = np.array([r[2] for r in rows])
    rec = {}
    for thr in (TAU, TAU2):
        by = defaultdict(list)
        for o, a, q in rows:
            by[o["tile_id"]].append(q >= thr)
        rec[thr] = {k: all(v) for k, v in by.items()}
    return {"mean_iou": float(qs.mean()), "frac_ge_0.7": float((qs >= 0.7).mean()), "frac_ge_0.5": float((qs >= 0.5).mean()),
            "tiles_recovered_0.7": int(sum(rec[TAU].values())), "tiles_recovered_0.5": int(sum(rec[TAU2].values())),
            "n_tiles": len(rec[TAU]), "rec_by_tile": rec[TAU], "n_auto": len(auto),
            "auto_bad": int(sum(q < 0.5 for q in auto)), "per_obj": {o["id"]: q for o, a, q in rows},
            "actions": dict(zip(*np.unique([r[1] for r in rows], return_counts=True)))}

def run(variant, seed):
    rng = np.random.default_rng(seed)
    model = RepairEffectivenessModel(ACTIONS, len(mu), tau=TAU)
    memory, hist = [], []
    verified = {}            # id -> final accepted box quality (human-verified)
    cost_total = 0.0; accepted = 0
    table = {}
    for r in range(ROUNDS + 1):
        if r > 0 and variant != "B0":
            spent = 0.0
            while spent < BUDGET:
                state = []
                for o in A:
                    if o["id"] in verified:
                        state.append({"id": o["id"], "image": o["tile_id"], "verified": True}); continue
                    a, p = choose(model, o, variant if variant not in ("B2", "B0") else "B4")
                    if variant in ("B5", "B6", "B7", "B8"):
                        pb = max(model.predict_all(XN[o["id"]]).values())
                    else:
                        pb = 0.5
                    state.append({"id": o["id"], "image": o["tile_id"], "verified": False, "f": 1 - pb, "p_best": pb,
                                  "cluster": CLUSTER[o["id"]], "compute_cost": sum(c["cost"] for c in o["candidates"].values())})
                nimg = defaultdict(int)
                for s in state:
                    nimg[s["image"]] += 1
                for s in state:
                    s["w_image"] = nimg[s["image"]]
                if variant in ("B5",):
                    sc = uncertainty_scores(state)
                elif variant in ("B2", "B8", "B0"):
                    sc = random_scores(state, rng)
                else:
                    sc = recovery_aware_scores(state, c_manual=C_MANUAL)
                if not sc:
                    break
                qid = max(sc, key=sc.get)
                o = next(x for x in A if x["id"] == qid)
                a, p = choose(model, o, variant if variant != "B0" else "B4")
                qa, qo = Q[qid][a], Q[qid]["keep_original"]
                x = XN[qid]
                if qa >= TAU:
                    cost, decision = 1.0, "approve"; verified[qid] = qa
                    model.add_partial(x, a, True)
                    memory.append({"source_image": o["source_image"], "suspected_failure": o["diagnosis"]["suspected_failure"], "shown_action": a, "shown_success": 1})
                elif qo >= TAU:
                    cost, decision = 1.0, "keep_original"; verified[qid] = qo
                    model.add_partial(x, a, False); model.add_partial(x, "keep_original", True)
                    memory.append({"source_image": o["source_image"], "suspected_failure": o["diagnosis"]["suspected_failure"], "shown_action": a, "shown_success": 0})
                else:
                    cost, decision = C_MANUAL, "manual_correction"; verified[qid] = 1.0   # corrected to y*
                    if variant == "B7":
                        model.add_partial(x, a, False)
                        memory.append({"source_image": o["source_image"], "suspected_failure": o["diagnosis"]["suspected_failure"], "shown_action": a, "shown_success": 0})
                    else:
                        r_i = dict(Q[qid])   # FULL outcome vector: all K candidates scored against y*
                        model.add_full_vector(x, r_i)
                        memory.append({"source_image": o["source_image"], "suspected_failure": o["diagnosis"]["suspected_failure"], "outcome_vector": r_i})
                spent += cost; cost_total += cost; accepted += 1
            if variant in ("B5", "B6", "B7", "B8"):
                model.fit(); model.version = f"policy_v{r}"
                table = procedure_table(memory, TAU) if variant != "B5" else {}
        # ---- measurements -------------------------------------------------------------------
        evB = evaluate_pool(model, B, variant, table)
        # Pool A utility U: tile recovered iff every object is human-verified (Q>=tau by construction) or
        # auto-accepted under the transfer gate with oracle-measured Q>=tau.
        evA = evaluate_pool(model, [o for o in A if o["id"] not in verified], variant, table)
        U, U07_agent = 0, 0
        for tid, os_ in tiles_of(A).items():
            ok = True; ok_agent = True
            for o in os_:
                if o["id"] in verified:
                    continue
                a, p = choose(model, o, variant)
                aa = variant in ("B6", "B7", "B8") and can_auto_accept(table, o["diagnosis"]["suspected_failure"], a, p, AUTO_T)
                if not (aa and Q[o["id"]][a] >= TAU):
                    ok = False
                if Q[o["id"]][a] < TAU:
                    ok_agent = False
            U += len(os_) * ok; U07_agent += len(os_) * ok_agent
        hist.append({"round": r, "policy_version": f"policy_v{r}" if variant in ("B5", "B6", "B7", "B8") else "static",
                     "human_cost_cum": cost_total, "accepted_cum": accepted, "U_A_accepted": U, "U_A_agent_best": U07_agent,
                     "U_A_max": len(A), "poolB": {k: v for k, v in evB.items() if k not in ("per_obj", "rec_by_tile")},
                     "poolB_per_obj": evB["per_obj"], "poolB_rec_by_tile": evB["rec_by_tile"],
                     "poolA_unverified_auto": {"n_auto": evA["n_auto"], "auto_bad": evA["auto_bad"]},
                     "p_snapshot": {a: round(model.predict(np.zeros(len(mu)), a), 4) for a in ACTIONS} if variant in ("B5", "B6", "B7", "B8") else None})
    return hist, table

def falsification_F1():
    succ = {a: np.array([Q[o["id"]][a] >= TAU for o in A]) for a in ACTIONS}
    glob = {a: float(v.mean()) for a, v in succ.items()}
    gbest = max(glob, key=glob.get)
    cl = np.array([CLUSTER[o["id"]] for o in A])
    rows = []
    for c in sorted(set(cl)):
        m = cl == c
        rates = {a: float(succ[a][m].mean()) for a in ACTIONS}
        b = max(rates, key=rates.get)
        rows.append({"cluster": int(c), "n": int(m.sum()), "best": b, "best_rate": rates[b], "global_best_rate_here": rates[gbest],
                     "margin": rates[b] - rates[gbest], "keep_original_rate": rates["keep_original"]})
    passing = [r for r in rows if r["n"] >= 15 and r["best"] != gbest and r["margin"] >= 0.05]
    oracle_any = float(np.mean([max(Q[o["id"]].values()) >= TAU for o in A]))
    return {"global_success_rates": glob, "global_best": gbest, "clusters": rows, "n_passing_clusters": len(passing),
            "PASS": len(passing) >= 2, "oracle_best_of_K_success_A": oracle_any}

def boot_ci(diff_by_tile, n=2000, seed=0):
    rng = np.random.default_rng(seed); keys = list(diff_by_tile)
    vals = []
    for _ in range(n):
        s = rng.choice(len(keys), len(keys), replace=True)
        num = sum(diff_by_tile[keys[i]][0] for i in s); den = sum(diff_by_tile[keys[i]][1] for i in s)
        vals.append(num / den)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def main():
    res = {"FEEDBACK_KIND": "SIMULATED FEEDBACK (oracle = EAGLE human OBBs, revealed only on query)",
           "n_A": len(A), "n_B": len(B), "actions": ACTIONS, "F1": falsification_F1(), "runs": {}}
    for v in ["B0", "B2", "B4", "B5", "B6", "B7", "B8"]:
        res["runs"][v] = {}
        for s in PRE["seeds"]:
            h, table = run(v, s)
            res["runs"][v][str(s)] = h
            if v == "B6" and s == 0:
                res["B6_seed0_procedure_table"] = table
        print(v, "done", flush=True)
    # C4 bootstrap: B6 round4 vs round0 on Pool B (seed 0), tile-cluster bootstrap of frac>=0.7
    h = res["runs"]["B6"]["0"]
    d = defaultdict(lambda: [0.0, 0])
    for o in B:
        d[o["tile_id"]][0] += (h[4]["poolB_per_obj"][o["id"]] >= TAU) - (h[0]["poolB_per_obj"][o["id"]] >= TAU); d[o["tile_id"]][1] += 1
    res["C4_bootstrap_ci_B6_r4_minus_r0"] = boot_ci(dict(d))
    # baseline-flagged tiles on Pool B
    flagged = sorted({o["tile_id"] for o in B if o["baseline_source"] in ("fallback", "corrected") or o["low_similarity"] or Q[o["id"]]["keep_original"] < TAU})
    res["poolB_baseline_flagged_tiles"] = flagged
    for v in res["runs"]:
        for s, hh in res["runs"][v].items():
            for row in hh:
                row["poolB_flagged_recovered"] = int(sum(row["poolB_rec_by_tile"][t] for t in flagged))
                del row["poolB_per_obj"]
    (ROOT / "experiments/results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "experiments/results/simulated_feedback_v1.json", "w"), indent=1, default=lambda x: int(x) if isinstance(x, np.integer) else str(x))
    print(json.dumps(res["F1"], indent=1, default=str)[:3000])

if __name__ == "__main__":
    main()
