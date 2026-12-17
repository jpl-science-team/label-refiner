#!/usr/bin/env python3
"""RECLAIM v3 human-feedback evaluation harness (criteria frozen in manifests/reclaim_v3_freeze.json).

Run AFTER real feedback rounds (nothing here is a result until real logs exist):
  # 1) agent candidates for the blinded reference tiles (only for tiles whose reference pass is COMPLETE)
  python experiments/v3/eval_human_rounds.py --build-eval-candidates --bucket cowc_reference_utah
  python experiments/v3/eval_human_rounds.py --build-eval-candidates --bucket cowc_reference_heldout_dev_mosaics
  # 2) evaluation
  python experiments/v3/eval_human_rounds.py --out experiments/results_v3/human_rounds_R1.json

Data: dev feedback logs (logs/v3/cowc_feedback_pool/*.jsonl; latest record per object), blinded reference logs
(logs/v3/<reference bucket>/*__p1.jsonl). The policy is trained ONLY on trainable dev records (assert_trainable).
Comparisons (all on IDENTICAL candidates; selection never sees reference geometry):
  * learning curves at matched HUMAN-TIME budgets (seconds of recorded active time):
      full-vector supervision (cost = active_ms) vs partial binary supervision (cost = t_decide_ms),
      for NeuralRankerV3 AND the feature-matched logistic model (always both), + static rules, best fixed procedure,
      stateless diagnostics, keep-original (B0) and oracle reference lines
  * feedback-efficiency: cumulative budgets of 0/25/50/100/200 complete corrections (+ all)
  * corrections vs approvals: gain over v3_init per human second for full vectors derived only from manual
    corrections vs only from approvals/keeps
  * acquisition replay (leak-free, acquisition_v3.simulate_revealed with logged costs revealed after selection)
  * annotation-level ablations (a)-(f)
  * every metric per source image, per city and per imaging condition; complete-image metrics (missing,
    duplicates, P/R/F1, matched IoU). Vehicles / overlapping tiles are never treated as independent domains:
    uncertainty = source-image cluster bootstrap (only when >= 2 source images).
"""
import argparse, glob, json, pickle, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.metrics import poly_iou
from evaluation.complete_image import complete_image_metrics, aggregate
from agent.policy.neural_ranker_v3 import NeuralRankerV3, FeatureMatchedLogistic, features_v3, DIAG_KEEP
from agent.diagnosis.candidate_diagnostics import DIAG_NAMES, stateless_diagnostic_scores
from agent.learning import supervision_v3 as SUP
from agent.verification import acquisition_v3 as ACQ

TAU = 0.70
TIME_BUDGETS_S = [0, 300, 600, 1200, 2400, 4800, None]
CORRECTION_BUDGETS = [0, 25, 50, 100, 200, None]
ORDER_SEEDS = [0, 1, 2, 3, 4]
RULES = {"Shadow inclusion": "shadow_exclusion_refit", "Segmentation leakage": "sam_negative_flanks",
         "Intensity clipping": "lr_two_pass@gamma_correction", "Low local contrast": "lr_two_pass@clahe",
         "Dense crowding": "sam_negative_flanks", "Orientation error": "sam_alt_axis_points",
         "Width/length underestimation": "size_prior_clamp", "None suspected": "keep_original"}
REF_BUCKETS = ("cowc_reference_utah", "cowc_reference_within_domain")


def read_log(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def latest_object_records(recs):
    out = {}
    for r in recs:
        if r.get("kind") == "object":
            out[(r["tile_id"], r["obj"])] = r
    return out


def load_dev(logdir):
    recs = []
    for p in sorted(glob.glob(str(Path(logdir) / "cowc_feedback_pool" / "*.jsonl"))):
        recs += read_log(p)
    latest = latest_object_records(recs)
    from agent.core_v3 import assert_trainable
    import partitions as PART
    canon = PART.load_canonical()
    dev = []
    for r in sorted(latest.values(), key=lambda r: (r["ts"], r["seq"])):
        if canon.is_quarantined(r):
            continue                      # preserved verbatim in the log, never trained on
        if r.get("protocol_arm", "standard") in ("conventional_inspection", "binary_verification"):
            continue                      # partial binary & conventional inspection arm logs never enter full-vector training
        if r["decision"] in SUP.RANKING_DECISIONS:
            assert_trainable(r); dev.append(r)
    return dev


def load_protocol_arm_logs(logdir):
    """Load the 3 timed experimental protocol arms separately by protocol_arm (never mixed into full-vector dev)."""
    by_arm = {"binary_verification": [], "complete_correction": [], "conventional_inspection": []}
    for p in sorted(glob.glob(str(Path(logdir) / "cowc_feedback_pool" / "*.jsonl"))):
        for r in read_log(p):
            arm = r.get("protocol_arm")
            if arm in by_arm:
                by_arm[arm].append(r)
    return by_arm


def load_reference(logdir, bucket, pass_id="p1"):
    """-> {tile_id: {"objects": {obj: obb|None(excluded)}, "added": [obb], "complete": bool, meta}}"""
    if bucket == "iaa_repeat" and pass_id == "p1":
        raise ValueError("iaa_repeat is a repeat pass and must be loaded with pass_id='iaa_repeat', never 'p1'")
    import partitions as PART
    canon = PART.load_canonical()
    allowed = canon.bucket(bucket)["allowed_partitions"]
    out = {}
    for p in sorted(glob.glob(str(Path(logdir) / bucket / f"*__{pass_id}.jsonl"))):
        for r in read_log(p):
            if canon.is_quarantined(r):
                continue
            part = canon.partition_of(r["source_image"])
            if part not in allowed or r["partition"] != part or r["bucket"] != bucket or r.get("pass_id") != pass_id:
                raise PART.PartitionViolation(f"{p} seq={r.get('seq')}: {r['source_image']} ({part}) does not belong to reference bucket {bucket}/{pass_id}")
            t = out.setdefault(r["tile_id"], {"objects": {}, "added": [], "complete": False, "city": r["city"], "source_image": r["source_image"],
                                              "imaging_condition": r["imaging_condition"], "partition": r["partition"]})
            if r["kind"] == "object":
                t["objects"][r["obj"]] = r["final_obb"] if r["decision"] == "reference_obb" else None
            elif r["kind"] == "tile" and r["decision"] in ("add_missing", "add_independent_ref"):
                t["added"].append(r["final_obb"])
            elif r["kind"] == "tile" and r["decision"] == "complete_tile":
                t["complete"] = True
    return out


# ------------------------------------------------------------------------------------------------ models
def train_models(dev_recs, regime, init=True):
    z = np.load(ROOT / "agent/policy/v3/eagle_init_training_set.npz")
    Fs = list(z["F"]) if init else []; Ys = list(z["Y"]) if init else []
    Ds = list(z["D"]) if init else []; Xs = list(z["X"]) if init else []; full = list(z["Y"]) if init else []
    partial_nn, partial_lg = [], []
    for r in dev_recs:
        c = r["candidates"]; diag = dict(zip(c["actions"], c["diag"]))
        F = features_v3(diag, c["x"], c["actions"]); D = np.array([[diag[a][n] for n in DIAG_NAMES] for a in c["actions"]])
        if regime == "full":
            fv = SUP.full_vector(r)
            Fs.append(F); Ys.append(fv); Ds.append(D); Xs.append(np.array(c["x"])); full.append(fv)
        else:
            Ds.append(D); Xs.append(np.array(c["x"])); full.append(None)
            for k, b in SUP.partial_labels(r):
                partial_nn.append((F, k, b)); partial_lg.append((len(Ds) - 1, k, b))
    nn = NeuralRankerV3(seed=0, version=f"eval_{regime}").fit(np.array(Fs, np.float32), np.array(Ys, np.float32), partial=partial_nn)
    lg = FeatureMatchedLogistic(list(z["actions"]), version=f"eval_{regime}_logistic").fit(Ds, Xs, full_vectors=full, partial=partial_lg)
    return nn, lg


def train_nodiag(dev_recs):
    """Ablation (c): NeuralRankerV3 without candidate-specific diagnostics (procedure one-hot + descriptors only)."""
    z = np.load(ROOT / "agent/policy/v3/eagle_init_training_set.npz"); nd = 2 * len(DIAG_KEEP)
    Fs = [f[:, nd:] for f in z["F"]]; Ys = list(z["Y"])
    for r in dev_recs:
        c = r["candidates"]; Fs.append(features_v3(dict(zip(c["actions"], c["diag"])), c["x"], c["actions"])[:, nd:]); Ys.append(SUP.full_vector(r))
    return NeuralRankerV3(seed=0, version="eval_nodiag").fit(np.array(Fs, np.float32), np.array(Ys, np.float32)), nd


def best_fixed(dev_recs, actions):
    if not dev_recs:
        z = np.load(ROOT / "agent/policy/v3/eagle_init_training_set.npz"); m = z["Y"].mean(0)
    else:
        m = np.mean([SUP.full_vector(r) for r in dev_recs], 0)
    return actions[int(np.argmax(m))]


# ------------------------------------------------------------------------------------------------ evaluation
def select_all(evc, method, models=None):
    """evc: {(tile, obj): candidate dict}; returns {(tile, obj): chosen index}"""
    out = {}
    for key, c in evc.items():
        A = c["actions"]; diag = dict(zip(A, c["diag"]))
        if method == "B0_keep_original":
            out[key] = A.index("keep_original")
        elif method == "static_rules":
            out[key] = A.index(RULES.get(c["suspected_failure"], "keep_original"))
        elif method == "static_best_fixed":
            out[key] = A.index(models)
        elif method == "stateless_diagnostics":
            s = stateless_diagnostic_scores(diag); out[key] = int(np.argmax([s[a] for a in A]))
        elif method == "neural":
            out[key] = int(np.argmax(models.scores(features_v3(diag, c["x"], A))))
        elif method == "neural_nodiag":
            nn, nd = models; out[key] = int(np.argmax(nn.scores(features_v3(diag, c["x"], A)[:, nd:])))
        elif method == "logistic":
            D = np.array([[diag[a][n] for n in DIAG_NAMES] for a in A]); out[key] = int(np.argmax(models.probs(D, np.array(c["x"]))))
        elif method == "oracle":
            out[key] = int(np.argmax(c["q"]))
    return out


def evaluate(evc, refs, choice):
    """Per-object IoU vs blinded reference + complete-image metrics, stratified."""
    per_obj = {k: evc[k]["q"][i] for k, i in choice.items()}
    groups = {"source_image": defaultdict(list), "city": defaultdict(list), "imaging_condition": defaultdict(list)}
    imgs = {"source_image": defaultdict(list), "city": defaultdict(list), "imaging_condition": defaultdict(list)}
    for (tid, obj), q in per_obj.items():
        m = refs[tid]
        for g in groups:
            groups[g][m[g]].append(q)
    for tid, m in refs.items():
        preds = [evc[(tid, o)]["obbs"][choice[(tid, o)]] for o in sorted({o for (t, o) in choice if t == tid})]
        preds += [ob for ob in m.get("lr_unmatched", [])]
        refl = [b for b in m["objects"].values() if b is not None] + m["added"]
        cim = complete_image_metrics(preds, refl)
        for g in imgs:
            imgs[g][m[g]].append(cim)
    def summ(v):
        v = np.array(v); return {"n_objects": int(len(v)), "mean_iou": float(v.mean()) if len(v) else None, "ge_0.7": float((v >= TAU).mean()) if len(v) else None}
    res = {"pooled": summ(list(per_obj.values()))}
    for g in groups:
        res["by_" + g] = {k: dict(summ(v), complete_image=aggregate(imgs[g][k])) for k, v in groups[g].items()}
    srcs = sorted(groups["source_image"])
    if len(srcs) >= 2:
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            pick = rng.choice(srcs, len(srcs)); vals = [q for s in pick for q in groups["source_image"][s]]
            bs.append(np.mean(vals))
        res["pooled"]["ci95_source_image_bootstrap"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res["complete_image_pooled"] = aggregate([c for v in imgs["source_image"].values() for c in v])
    return res


def budget_subset(dev, regime, budget_s=None, n_corrections=None, order_seed=None):
    recs = list(dev)
    if order_seed is not None:      # tile-level permutation (vehicles of a tile stay together, chronological inside)
        tiles = sorted({r["tile_id"] for r in recs}); rng = np.random.default_rng(order_seed); rng.shuffle(tiles)
        pos = {t: k for k, t in enumerate(tiles)}; recs.sort(key=lambda r: (pos[r["tile_id"]], r["seq"]))
    out, spent, nc = [], 0.0, 0
    for r in recs:
        c = SUP.cost_ms(r, regime) / 1000.0
        if budget_s is not None and spent + c > budget_s:
            break
        if n_corrections is not None and r["decision"] == "manual_correction" and nc >= n_corrections:
            break
        out.append(r); spent += c; nc += r["decision"] == "manual_correction"
    return out, spent, nc


def run(dev, evc, refs, quick=False):
    A = next(iter(evc.values()))["actions"]
    seeds = ORDER_SEEDS[:1] if quick else ORDER_SEEDS
    res = {"n_dev_records": len(dev), "n_eval_objects": len(evc), "n_eval_tiles": len(refs),
           "dev_decisions": {d: sum(r["decision"] == d for r in dev) for d in SUP.RANKING_DECISIONS},
           "dev_seconds_full": sum(SUP.cost_ms(r, "full") for r in dev) / 1000, "dev_seconds_partial": sum(SUP.cost_ms(r, "partial") for r in dev) / 1000}
    nn0, lg0 = train_models([], "full")
    res["reference_lines"] = {m: evaluate(evc, refs, select_all(evc, m, mod)) for m, mod in
                              [("B0_keep_original", None), ("static_rules", None), ("static_best_fixed", best_fixed(dev, A)),
                               ("stateless_diagnostics", None), ("oracle", None), ("v3_init_neural", None), ("v3_init_logistic", None)]
                              if m not in ("v3_init_neural", "v3_init_logistic")}
    res["reference_lines"]["v3_init_neural"] = evaluate(evc, refs, select_all(evc, "neural", nn0))
    res["reference_lines"]["v3_init_logistic"] = evaluate(evc, refs, select_all(evc, "logistic", lg0))
    curves = []
    for regime in ("full", "partial"):
        for B in ([0, 60, None] if quick else TIME_BUDGETS_S):
            for sd in ([None] + seeds):
                sub, spent, nc = budget_subset(dev, regime, budget_s=B, order_seed=sd)
                nn, lg = train_models(sub, regime)
                curves.append({"regime": regime, "budget_s": B, "order_seed": sd, "n_records": len(sub), "spent_s": spent, "n_corrections": nc,
                               "neural": evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"],
                               "logistic": evaluate(evc, refs, select_all(evc, "logistic", lg))["pooled"]})
    res["learning_curves_matched_time"] = curves
    eff = []
    for N in ([0, 1, None] if quick else CORRECTION_BUDGETS):
        sub, spent, nc = budget_subset(dev, "full", n_corrections=N)
        reached = N is None or nc >= N
        nn, lg = train_models(sub, "full")
        eff.append({"corrections_budget": N, "corrections_reached": nc, "budget_reached": reached, "spent_s": spent,
                    "neural": evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"],
                    "logistic": evaluate(evc, refs, select_all(evc, "logistic", lg))["pooled"]})
    res["feedback_efficiency_corrections"] = eff
    corr = [r for r in dev if r["decision"] == "manual_correction"]; appr = [r for r in dev if r["decision"] != "manual_correction"]
    base = res["reference_lines"]["v3_init_neural"]["pooled"]["mean_iou"]; out = {}
    for name, sub in (("corrections_only", corr), ("approvals_keeps_only", appr)):
        secs = sum(SUP.cost_ms(r, "full") for r in sub) / 1000
        nn, lg = train_models(sub, "full"); m = evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"]["mean_iou"]
        ml = evaluate(evc, refs, select_all(evc, "logistic", lg))["pooled"]["mean_iou"]
        out[name] = {"n": len(sub), "seconds": secs, "neural_mean_iou": m, "logistic_mean_iou": ml,
                     "neural_gain_per_hour": ((m - base) / secs * 3600) if secs > 0 else None}
    s_c = out["corrections_only"]["seconds"]; s_a = out["approvals_keeps_only"]["seconds"]
    if s_c > 0 and s_a > 0:     # matched time: the cheaper of the two budgets
        Bm = min(s_c, s_a); m2 = {}
        for name, sub in (("corrections_only", corr), ("approvals_keeps_only", appr)):
            s2, sp, _ = budget_subset(sub, "full", budget_s=Bm); nn, _ = train_models(s2, "full")
            m2[name] = {"seconds": sp, "neural_mean_iou": evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"]["mean_iou"]}
        out["matched_time"] = m2
    res["corrections_vs_approvals"] = out
    nnF, lgF = train_models(dev, "full"); nnP, lgP = train_models(dev, "partial"); nd = train_nodiag(dev)
    res["ablations"] = {
        "full_reclaim": evaluate(evc, refs, select_all(evc, "neural", nnF))["pooled"],
        "a_no_feedback_updates": res["reference_lines"]["v3_init_neural"]["pooled"],
        "b_no_full_vector_supervision": evaluate(evc, refs, select_all(evc, "neural", nnP))["pooled"],
        "c_no_candidate_diagnostics": evaluate(evc, refs, select_all(evc, "neural_nodiag", nd))["pooled"],
        "d_logistic_instead_of_neural": evaluate(evc, refs, select_all(evc, "logistic", lgF))["pooled"],
        "f_no_adaptive_repair_selection": evaluate(evc, refs, select_all(evc, "static_best_fixed", best_fixed(dev, A)))["pooled"]}
    res["ablations"]["e_no_prioritized_query_selection"] = acquisition_replay(dev, lg0, quick)
    res["full_supervision_by_stratum"] = evaluate(evc, refs, select_all(evc, "neural", nnF))
    return res


def acquisition_replay(dev, lg0, quick=False):
    """Leak-free replay on the real feedback pool: strategies see only predicted f (v3_init logistic); the logged
    human time of a vehicle is revealed only after it is selected. Value = original boxes found wrong
    (IoU(original, final) < tau) per human second."""
    priv = []
    for r in dev:
        c = r["candidates"]; diag = dict(zip(c["actions"], c["diag"])); A = c["actions"]
        D = np.array([[diag[a][n] for n in DIAG_NAMES] for a in A]); p = lg0.probs(D, np.array(c["x"]))
        f = float(1 - p[A.index("keep_original")])
        priv.append({"id": f"{r['tile_id']}#{r['obj']}", "image": r["tile_id"], "obj": r["obj"], "f": f, "p_best": float(p.max()),
                     "verified": False, "flagged": f >= 0.5, "true_cost": SUP.cost_ms(r, "full") / 1000,
                     "wrong": poly_iou(r["original_obb"], SUP.final_geometry(r)) < TAU})
    by = {p["id"]: p for p in priv}
    total = sum(p["true_cost"] for p in priv); out = {}
    for s in ACQ.STRATEGIES:
        runs = []
        for sd in ([0] if s != "random" else range(3 if quick else 20)):
            q, _, _ = ACQ.simulate_revealed(priv, s, lambda i: by[i]["true_cost"], seed=sd)
            c = 0.0; found = 0; area = 0.0; prev_c = 0.0
            for qid, cost in q:
                area += found * cost; c += cost; found += by[qid]["wrong"]
            nw = sum(p["wrong"] for p in priv)
            runs.append({"auc_wrong_found_norm": (area / (total * nw)) if total > 0 and nw > 0 else None})
        out[s] = {"auc_wrong_found_norm": float(np.mean([r["auc_wrong_found_norm"] or 0 for r in runs]))}
    return out


def build_eval_candidates(bucket, logdir, out, use_sam=True):
    from agent.core_v3 import AgentV3
    refs = load_reference(logdir, bucket)
    ag = AgentV3(bucket, "EVAL_CANDIDATES", use_sam=use_sam, pass_id="eval_candidates_never_shown")   # canonical tiles only
    evc = {}
    for tid, m in refs.items():
        if not m["complete"]:
            print(f"skip {tid}: blinded reference pass not complete"); continue
        for obj, ref in m["objects"].items():
            if ref is None or obj >= len(ag.tiles[tid]["objects"]) or ag.tiles[tid]["objects"][obj]["point_source"] == "human_added":
                continue
            o, x, susp = ag._object_features(tid, obj, list(__import__("agent.tools.library", fromlist=["ACTIONS"]).ACTIONS))
            A = list(o)
            evc[(tid, obj)] = {"actions": A, "obbs": [o[a]["obb"] for a in A], "diag": [o[a]["diag"] for a in A], "x": x, "suspected_failure": susp}
        m["lr_unmatched"] = [q["original_obb"] for q in ag.tiles[tid]["objects"] if q["point_source"] == "lr_obb_center"]
    pickle.dump({"evc": evc, "lr_unmatched": {t: m.get("lr_unmatched", []) for t, m in refs.items()}}, open(out, "wb"))
    print(f"eval candidates: {len(evc)} objects -> {out}")


def attach_q(evc, refs):
    for (tid, obj), c in evc.items():
        ref = refs[tid]["objects"][obj]
        c["q"] = [poly_iou(o, ref) for o in c["obbs"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default=str(ROOT / "logs/v3"))
    ap.add_argument("--build-eval-candidates", action="store_true"); ap.add_argument("--bucket", default="cowc_reference_utah")
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--eval-buckets", nargs="+", default=list(REF_BUCKETS))
    ap.add_argument("--out", default=str(ROOT / "experiments/results_v3/human_rounds.json")); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cache = ROOT / "experiments/cache"; cache.mkdir(parents=True, exist_ok=True)
    if a.build_eval_candidates:
        return build_eval_candidates(a.bucket, a.logdir, cache / f"eval_candidates_v3_{a.bucket}.pkl", not a.no_sam)
    dev = load_dev(a.logdir)
    result = {"FEEDBACK_KIND": "REAL human feedback (COWC)", "generated": time.strftime("%Y-%m-%d %H:%M:%S %z"), "per_eval_bucket": {}}
    for b in a.eval_buckets:
        refs = {t: m for t, m in load_reference(a.logdir, b).items() if m["complete"]}
        p = cache / f"eval_candidates_v3_{b}.pkl"
        if not refs or not p.exists():
            result["per_eval_bucket"][b] = {"status": "no complete blinded reference tiles / eval candidates yet"}; continue
        E = pickle.load(open(p, "rb")); evc = {k: v for k, v in E["evc"].items() if k[0] in refs}
        for t in refs:
            refs[t]["lr_unmatched"] = E["lr_unmatched"].get(t, [])
        attach_q(evc, refs)
        result["per_eval_bucket"][b] = run(dev, evc, refs, a.quick)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({b: (v.get("ablations", {}).get("full_reclaim") if isinstance(v, dict) else v) for b, v in result["per_eval_bucket"].items()}, indent=1, default=float))
    return result


if __name__ == "__main__":
    main()
