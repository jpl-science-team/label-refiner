#!/usr/bin/env python3
"""RECLAIM v3.3 human-feedback evaluation harness (frozen criteria in manifests/reclaim_v3_freeze.json + v3.2/v3.3 amendments).

Run AFTER real feedback rounds (nothing here is a result until real logs exist):
  # 1) agent candidates for the blinded reference tiles (only for tiles whose reference pass is COMPLETE)
  python experiments/v3/eval_human_rounds.py --build-eval-candidates --bucket cowc_reference_utah
  python experiments/v3/eval_human_rounds.py --build-eval-candidates --bucket cowc_reference_within_domain
  # 2) evaluation
  python experiments/v3/eval_human_rounds.py --out experiments/results_v3/human_rounds_R1.json

Key v3.3 guarantees:
  * Fail-closed log integrity validation at every entry point (hash chain, canonical partition, policy hashes,
    pass_id, supersession history, candidate identity, version-aware timing replay).
  * Shared cumulative dev loader (identical to operational AgentV3.policy_update()).
  * Point-free blinded reference reconstruction (revisions/supersessions deduplicated, pre/post-overlay preserved)
    + deterministic 1-to-1 Hungarian point-to-reference association (frozen 3.375 m / 2.0 px containment gate).
  * Repair candidates generated strictly from original imagery, original points, and VS Label Refiner outputs
    for ALL eligible input objects (including unmatched/duplicate/non-vehicle points; reference geometry NEVER leaked).
  * Paired source-mosaic cluster bootstrap (2,000 resamples, seeded) on paired differences (RECLAIM - comparator)
    + frozen H1-H6 evaluation + explicit n=2 within-domain small-cluster caveat.
  * Unreached count/time budgets explicitly marked status='unreached' (never extrapolated).
  * Timed 3-arm protocol analysis kept strictly separate from offline simulated partial supervision.
"""
import argparse, glob, json, pickle, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.metrics import poly_iou, object_errors
from evaluation.complete_image import (
    complete_image_metrics,
    aggregate,
    detailed_geometry_summary,
    previously_discarded_recovery,
    point_level_completeness_metrics,
    incorrect_acceptance_from_decisions,
)
from evaluation.log_integrity import validate_log_file, validate_log_records
from evaluation.reference_v3 import (
    reconstruct_tile_references,
    associate_points_to_references,
    ASSOCIATION_GATE_M,
    CONTAINMENT_BUFFER_PX,
)
from evaluation.timing_v3 import summarize_timing
from agent.policy.neural_ranker_v3 import NeuralRankerV3, FeatureMatchedLogistic, features_v3, DIAG_KEEP
from agent.diagnosis.candidate_diagnostics import DIAG_NAMES, stateless_diagnostic_scores
from agent.learning import supervision_v3 as SUP
from agent.verification import acquisition_v3 as ACQ

TAU = 0.70
TIME_BUDGETS_S = [0, 300, 600, 1200, 2400, 4800, None]
CORRECTION_BUDGETS = [0, 25, 50, 100, 200, None]
ORDER_SEEDS = [0, 1, 2, 3, 4]
RULES = {
    "Shadow inclusion": "shadow_exclusion_refit",
    "Segmentation leakage": "sam_negative_flanks",
    "Intensity clipping": "lr_two_pass@gamma_correction",
    "Low local contrast": "lr_two_pass@clahe",
    "Dense crowding": "sam_negative_flanks",
    "Orientation error": "sam_alt_axis_points",
    "Width/length underestimation": "size_prior_clamp",
    "None suspected": "keep_original",
}
REF_BUCKETS = ("cowc_reference_utah", "cowc_reference_within_domain")


def read_log(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def latest_object_records(recs):
    out = {}
    for r in recs:
        if r.get("kind") == "object":
            out[(r["tile_id"], r["obj"])] = r
    return out


def load_dev(logdir):
    """Cumulative trainable dev records — uses the exact same loader as operational AgentV3.policy_update()."""
    from agent.core_v3 import collect_cumulative_dev_records
    dev, _ = collect_cumulative_dev_records(logdir, validate_integrity=True)
    return dev


def load_protocol_arm_logs(logdir):
    """Load and fail-closed validate the 3 timed experimental protocol arms separately by protocol_arm."""
    by_arm = {"binary_verification": [], "complete_correction": [], "conventional_inspection": []}
    for p in sorted(glob.glob(str(Path(logdir) / "cowc_feedback_pool" / "*.jsonl"))):
        recs, _ = validate_log_file(p, expected_bucket="cowc_feedback_pool", allow_legacy_replay=True)
        for r in recs:
            arm = r.get("protocol_arm")
            if arm in by_arm:
                by_arm[arm].append(r)
    return by_arm


def load_reference(logdir, bucket, pass_id="p1"):
    """Fail-closed load & reconstruct independent reference label sets for a blinded reference bucket.

    Respects revisions/supersessions (zero duplicate counting of revised add_independent_ref boxes) and preserves
    pre-overlay vs post-overlay audit annotations.
    """
    if bucket == "iaa_repeat" and pass_id == "p1":
        raise ValueError("iaa_repeat is a repeat pass and must be loaded with pass_id='iaa_repeat', never 'p1'")
    import partitions as PART
    canon = PART.load_canonical()
    allowed = canon.bucket(bucket)["allowed_partitions"]
    all_recs = []
    for p in sorted(glob.glob(str(Path(logdir) / bucket / f"*__{pass_id}.jsonl"))):
        recs, _ = validate_log_file(p, expected_bucket=bucket, expected_pass_id=pass_id, allow_legacy_replay=True)
        for r in recs:
            if canon.is_quarantined(r):
                continue
            part = canon.partition_of(r["source_image"])
            if part not in allowed or r["partition"] != part or r["bucket"] != bucket or r.get("pass_id") != pass_id:
                raise PART.PartitionViolation(
                    f"{p} seq={r.get('seq')}: {r['source_image']} ({part}) does not belong to reference bucket {bucket}/{pass_id}"
                )
            all_recs.append(r)
    return reconstruct_tile_references(all_recs)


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


# ------------------------------------------------------------------------------------------------ paired statistics
def paired_cluster_bootstrap(per_obj_a, per_obj_b, obj_to_cluster, n_resamples=2000, seed=0):
    """Paired source-mosaic cluster bootstrap for (method_A - method_B) over identical reference objects & mosaics."""
    common_keys = sorted(set(per_obj_a) & set(per_obj_b))
    if not common_keys:
        return {
            "status": "unavailable",
            "n_objects": 0,
            "n_clusters": 0,
            "delta_mean": None,
            "ci95": None,
            "per_cluster_deltas": {},
        }
    by_cluster = defaultdict(list)
    for k in common_keys:
        by_cluster[obj_to_cluster[k]].append(float(per_obj_a[k]) - float(per_obj_b[k]))
    clusters = sorted(by_cluster)
    all_diffs = [d for cl in clusters for d in by_cluster[cl]]
    delta_mean = float(np.mean(all_diffs))
    per_cluster = {
        cl: {"n_objects": len(vals), "delta_mean": float(np.mean(vals))}
        for cl, vals in by_cluster.items()
    }
    ci95 = None
    if len(clusters) >= 2:
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(n_resamples):
            pick = rng.choice(clusters, len(clusters), replace=True)
            vals = [d for cl in pick for d in by_cluster[cl]]
            bs.append(float(np.mean(vals)))
        ci95 = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    caveat = (
        f"Small-cluster limitation: only {len(clusters)} source mosaics; report per-mosaic point estimates individually rather than overstating mosaic-bootstrap precision."
        if len(clusters) < 5 else None
    )
    return {
        "status": "computed",
        "n_objects": len(common_keys),
        "n_clusters": len(clusters),
        "n_resamples": n_resamples,
        "seed": seed,
        "delta_mean": delta_mean,
        "ci95": ci95,
        "ci95_lower_gt_0": bool(ci95 is not None and ci95[0] > 0.0),
        "per_cluster_deltas": per_cluster,
        "small_cluster_caveat": caveat,
    }


# ------------------------------------------------------------------------------------------------ evaluation
def select_all(evc, method, models=None):
    """evc: {(tile, obj): candidate dict}; returns {(tile, obj): chosen index} for ALL eligible input objects."""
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


def _density_stratum(n_objs):
    if n_objs < 10:
        return "sparse(<10)"
    if n_objs < 40:
        return "medium(10-39)"
    return "dense(>=40)"


def evaluate(evc, refs, choice, *, is_raw_vs_lr=False, baseline_tile_metrics=None, gsd_m=0.15):
    """Compute matched-object geometric quality + complete-image metrics + full stratifications."""
    # Matched-object geometric metrics (evaluated ONLY on objects matched to an independent reference vehicle;
    # unmatched reference vehicles & unmatched predictions are explicitly captured in complete-image metrics!)
    matched_preds, matched_refs, matched_ious = [], [], {}
    per_obj_ge70 = {}
    obj_to_mosaic = {}
    groups = {
        "source_image": defaultdict(list),
        "city": defaultdict(list),
        "imaging_condition": defaultdict(list),
        "density_stratum": defaultdict(list),
        "color_mode": defaultdict(list),
        "brightness_bin": defaultdict(list),
        "contrast_bin": defaultdict(list),
        "suspected_failure": defaultdict(list),
    }
    imgs = {g: defaultdict(list) for g in ("source_image", "city", "imaging_condition", "density_stratum", "color_mode", "brightness_bin", "contrast_bin")}

    for (tid, obj), idx in choice.items():
        c = evc[(tid, obj)]
        if c.get("matched_to_ref", True) and c.get("ref_obb") is not None:
            q = float(c["q"][idx])
            pred_obb = c["obbs"][idx]
            ref_obb = c["ref_obb"]
            matched_preds.append(pred_obb)
            matched_refs.append(ref_obb)
            matched_ious[(tid, obj)] = q
            per_obj_ge70[(tid, obj)] = 1.0 if q >= TAU else 0.0
            m = refs[tid]
            obj_to_mosaic[(tid, obj)] = m["source_image"]
            dens = m.get("density_stratum") or _density_stratum(len(m.get("active_refs", [])) or len(m.get("objects", {})))
            cm = m.get("color_mode", "unknown")
            bb = m.get("brightness_bin", "unknown")
            cb = m.get("contrast_bin", "unknown")
            groups["source_image"][m["source_image"]].append((pred_obb, ref_obb))
            groups["city"][m["city"]].append((pred_obb, ref_obb))
            groups["imaging_condition"][m["imaging_condition"]].append((pred_obb, ref_obb))
            groups["density_stratum"][dens].append((pred_obb, ref_obb))
            groups["color_mode"][cm].append((pred_obb, ref_obb))
            groups["brightness_bin"][bb].append((pred_obb, ref_obb))
            groups["contrast_bin"][cb].append((pred_obb, ref_obb))
            groups["suspected_failure"][c.get("suspected_failure", "unknown")].append((pred_obb, ref_obb))

    tile_cims = {}
    for tid, m in refs.items():
        # Include ALL predictions on this tile (matched AND unmatched input objects)
        preds = []
        for o in sorted({o for (t, o) in choice if t == tid}):
            c = evc[(tid, o)]
            if is_raw_vs_lr and c.get("baseline_source") in ("lr_dropped_placeholder", "fallback"):
                # Raw VS Label Refiner baseline excludes reconstructed placeholders
                continue
            preds.append(c["obbs"][choice[(tid, o)]])
        preds += [ob for ob in m.get("lr_unmatched", [])]
        # Full independent reference denominator (every active reference vehicle, pre- and post-overlay)
        if m.get("active_refs"):
            refl = [e["obb"] for e in m["active_refs"]]
        else:
            refl = [b for b in m["objects"].values() if b is not None] + m["added"]
        cim = complete_image_metrics(preds, refl)
        tile_cims[tid] = cim
        dens = m.get("density_stratum") or _density_stratum(len(refl))
        imgs["source_image"][m["source_image"]].append(cim)
        imgs["city"][m["city"]].append(cim)
        imgs["imaging_condition"][m["imaging_condition"]].append(cim)
        imgs["density_stratum"][dens].append(cim)
        imgs["color_mode"][m.get("color_mode", "unknown")].append(cim)
        imgs["brightness_bin"][m.get("brightness_bin", "unknown")].append(cim)
        imgs["contrast_bin"][m.get("contrast_bin", "unknown")].append(cim)

    geom_pooled = detailed_geometry_summary(matched_preds, matched_refs, gsd_m=gsd_m)
    # Backwards-compatible aliases alongside detailed v3.3 fields
    pooled = dict(
        geom_pooled,
        n_objects=geom_pooled["n_matched_objects"],
        ge_0_7=geom_pooled["frac_iou_ge_0.70"],
        **{"ge_0.7": geom_pooled["frac_iou_ge_0.70"]},
    )
    srcs = sorted(groups["source_image"])
    if len(srcs) >= 2:
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            pick = rng.choice(srcs, len(srcs), replace=True)
            vals = [poly_iou(p, r) for s in pick for p, r in groups["source_image"][s]]
            if vals:
                bs.append(float(np.mean(vals)))
        if bs:
            pooled["ci95_source_image_bootstrap"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res = {
        "pooled": pooled,
        "matched_object_geometry": geom_pooled,
        "complete_image_pooled": aggregate(list(tile_cims.values())),
        "_per_obj_iou": matched_ious,
        "_per_obj_ge70": per_obj_ge70,
        "_obj_to_mosaic": obj_to_mosaic,
        "_tile_cims": tile_cims,
    }
    if baseline_tile_metrics is not None:
        res["previously_discarded_recovery"] = previously_discarded_recovery(baseline_tile_metrics, tile_cims)
    for g in groups:
        res["by_" + g] = {}
        for k, pairs in groups[g].items():
            ps = [p for p, _ in pairs]; rs = [r for _, r in pairs]
            gs = detailed_geometry_summary(ps, rs, gsd_m=gsd_m)
            entry = dict(gs, n_objects=gs["n_matched_objects"], **{"ge_0.7": gs["frac_iou_ge_0.70"]})
            if g in imgs and k in imgs[g]:
                entry["complete_image"] = aggregate(imgs[g][k])
            res["by_" + g][k] = entry
    return res


def _strip_internal(ev_dict):
    return {k: v for k, v in ev_dict.items() if not k.startswith("_")}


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


def evaluate_hypotheses_h1_h6(ev_full, ev_b0, ev_best_fixed, ev_stateless, ev_init, ev_partial, ev_logistic,
                              corrections_vs_approvals, n_mosaics, *, within_domain_res=None):
    """Evaluate frozen H1-H6 rules using paired source-mosaic cluster bootstrap (2,000 resamples)."""
    obj_to_m = ev_full["_obj_to_mosaic"]
    # H1 comparator = best of {static_best_fixed, stateless_diagnostics, v3_init_neural}
    cands_h1 = [("static_best_fixed", ev_best_fixed), ("stateless_diagnostics", ev_stateless), ("v3_init_neural", ev_init)]
    best_name, best_ev = max(cands_h1, key=lambda kv: kv[1]["pooled"]["mean_iou"] or -1.0)
    h1_iou = paired_cluster_bootstrap(ev_full["_per_obj_iou"], best_ev["_per_obj_iou"], obj_to_m, n_resamples=2000, seed=0)
    h1_ge70 = paired_cluster_bootstrap(ev_full["_per_obj_ge70"], best_ev["_per_obj_ge70"], obj_to_m, n_resamples=2000, seed=1)
    h1_pass = bool(
        h1_iou["delta_mean"] is not None and h1_ge70["delta_mean"] is not None
        and h1_iou["delta_mean"] >= 0.010 and h1_ge70["delta_mean"] >= 0.020
        and h1_iou["ci95_lower_gt_0"] and h1_ge70["ci95_lower_gt_0"]
    )

    # H2: full-vector vs partial binary (paired on identical objects/mosaics)
    h2_iou = paired_cluster_bootstrap(ev_full["_per_obj_iou"], ev_partial["_per_obj_iou"], obj_to_m, n_resamples=2000, seed=2)
    h2_pass = bool(h2_iou["delta_mean"] is not None and h2_iou["delta_mean"] > 0.0 and h2_iou["ci95_lower_gt_0"])

    # H3: neural vs feature-matched logistic at 'all'
    h3_all = paired_cluster_bootstrap(ev_full["_per_obj_iou"], ev_logistic["_per_obj_iou"], obj_to_m, n_resamples=2000, seed=3)

    # H4: corrections gain per human hour > approvals/keeps gain per human hour
    g_corr = (corrections_vs_approvals.get("corrections_only") or {}).get("neural_gain_per_hour")
    g_appr = (corrections_vs_approvals.get("approvals_keeps_only") or {}).get("neural_gain_per_hour")
    h4_pass = bool(g_corr is not None and g_appr is not None and g_corr > g_appr)

    # H5: per-mosaic positive direction across source mosaics
    pos_mosaics = sum(1 for v in h1_iou["per_cluster_deltas"].values() if v["delta_mean"] > 0.0)

    # H6: complete-image F1 >= B0 without increasing duplicate_rate or missing_rate
    c_full = ev_full["complete_image_pooled"]
    c_b0 = ev_b0["complete_image_pooled"]
    h6_pass = bool(
        c_full["f1"] >= c_b0["f1"]
        and c_full["duplicate_rate"] <= c_b0["duplicate_rate"] + 1e-12
        and c_full["missing_rate"] <= c_b0["missing_rate"] + 1e-12
    )
    return {
        "H1_reclaim_vs_best_non_feedback": {
            "comparator": best_name,
            "paired_mean_iou": h1_iou,
            "paired_frac_ge_0.70": h1_ge70,
            "thresholds": {"delta_mean_iou_ge": 0.010, "delta_frac_ge_0.70_ge": 0.020, "ci95_lower_gt_0": True},
            "meets_frozen_rule": h1_pass,
        },
        "H2_full_vs_partial_supervision": {
            "paired_mean_iou": h2_iou,
            "meets_frozen_rule": h2_pass,
        },
        "H3_neural_vs_logistic": {
            "paired_mean_iou_at_all": h3_all,
            "meets_at_all": bool(h3_all["delta_mean"] is not None and h3_all["delta_mean"] > 0.0),
        },
        "H4_corrections_vs_approvals_per_hour": {
            "corrections_gain_per_hour": g_corr,
            "approvals_keeps_gain_per_hour": g_appr,
            "meets_frozen_rule": h4_pass,
        },
        "H5_cross_mosaic_consistency": {
            "n_mosaics": n_mosaics,
            "n_positive_mosaics": pos_mosaics,
            "per_mosaic_deltas": h1_iou["per_cluster_deltas"],
            "meets_frozen_rule_utah_6_of_9": (pos_mosaics >= 6) if n_mosaics >= 9 else None,
            "small_cluster_caveat": h1_iou.get("small_cluster_caveat"),
        },
        "H6_complete_image_f1_vs_raw_vs_lr": {
            "reclaim_f1": c_full["f1"],
            "raw_vs_lr_f1": c_b0["f1"],
            "reclaim_duplicate_rate": c_full["duplicate_rate"],
            "raw_vs_lr_duplicate_rate": c_b0["duplicate_rate"],
            "reclaim_missing_rate": c_full["missing_rate"],
            "raw_vs_lr_missing_rate": c_b0["missing_rate"],
            "meets_frozen_rule": h6_pass,
        },
    }


def analyze_protocol_arms(arm_logs, *, independent_refs_by_tile=None, cowc_dots_by_tile=None, gsd_m=0.15):
    """Analyze the 3 randomized timed protocol arms separately (conventional_inspection, binary_verification, complete_correction).

    Strictly separates actual human binary_verification arm results from offline simulated partial supervision.
    Never treats human approval as proof of geometric correctness: independent geometric quality is computed ONLY
    when independent reference OBBs exist; otherwise explicitly marked unavailable.
    """
    out = {"analysis_kind": "DIRECT_HUMAN_TIMED_PROTOCOL_ARMS (separate from offline simulated partial supervision)", "arms": {}}
    for arm in ("conventional_inspection", "binary_verification", "complete_correction"):
        recs = arm_logs.get(arm, [])
        if not recs:
            out["arms"][arm] = {"status": "no_logs_yet", "n_records": 0}
            continue
        obj_recs = [r for r in recs if r.get("kind") == "object"]
        latest = latest_object_records(obj_recs)
        final_boxes_by_tile = defaultdict(list)
        for (tid, obj), r in latest.items():
            if r.get("final_obb") is not None and r.get("decision") not in ("mark_duplicate", "not_vehicle", "quarantine", "reject_candidate"):
                final_boxes_by_tile[tid].append((obj, r["final_obb"]))

        # Point-level completeness audit (if COWC dots provided; explicitly NOT geometric OBB ground truth)
        point_audit = None
        if cowc_dots_by_tile:
            pa = {}
            for tid, dots in cowc_dots_by_tile.items():
                if tid in final_boxes_by_tile:
                    pa[tid] = point_level_completeness_metrics([b for _, b in final_boxes_by_tile[tid]], dots)
            if pa:
                point_audit = {
                    "note": "COWC center points support completeness auditing only; NOT independent OBB geometry ground truth",
                    "n_tiles": len(pa),
                    "mean_point_coverage": float(np.mean([v["point_coverage"] for v in pa.values()])),
                    "mean_missing_rate": float(np.mean([v["missing_rate"] for v in pa.values()])),
                    "per_tile": pa,
                }

        # Independent OBB geometric verification (ONLY when independent_refs_by_tile exists for these tiles)
        indep_geom = {"status": "independent_ref_obbs_unavailable", "note": "Independent reference OBBs do not yet exist for the 18 COWC protocol-arm tiles."}
        n_repaired_ok = None
        n_recovered_tiles = None
        incorrect_acc = None
        if independent_refs_by_tile:
            cims = []
            ref_by_key = {}
            repaired_ok = 0
            for tid, pairs in final_boxes_by_tile.items():
                if tid not in independent_refs_by_tile:
                    continue
                rm = independent_refs_by_tile[tid]
                refl = [e["obb"] for e in rm["active_refs"]] if rm.get("active_refs") else [b for b in rm.get("objects", {}).values() if b is not None]
                preds = [b for _, b in pairs]
                cim = complete_image_metrics(preds, refl)
                cims.append(cim)
                for obj, b in pairs:
                    if obj in rm.get("objects", {}):
                        ref_by_key[(tid, obj)] = rm["objects"][obj]
                        if rm["objects"][obj] is not None and poly_iou(b, rm["objects"][obj]) >= TAU:
                            repaired_ok += 1
            if cims:
                agg = aggregate(cims)
                n_repaired_ok = repaired_ok
                n_recovered_tiles = agg["complete_tile_recovery_count"]
                indep_geom = {"status": "verified_against_independent_refs", "complete_image": agg}
                if ref_by_key:
                    incorrect_acc = incorrect_acceptance_from_decisions(list(latest.values()), ref_by_key)

        t_sum = summarize_timing(recs, n_repaired_annotations=n_repaired_ok, n_recovered_tiles=n_recovered_tiles)
        out["arms"][arm] = {
            "status": "analyzed",
            "n_records": len(recs),
            "n_unique_objects": len(latest),
            "decisions": {d: sum(r["decision"] == d for r in latest.values()) for d in sorted({r["decision"] for r in latest.values()})},
            "timing": t_sum,
            "cowc_point_completeness_audit": point_audit,
            "independent_obb_verification": indep_geom,
            "incorrect_acceptance": incorrect_acc,
        }
    return out


def run(dev, evc, refs, quick=False, arm_logs=None, independent_arm_refs=None):
    A = next(iter(evc.values()))["actions"]
    seeds = ORDER_SEEDS[:1] if quick else ORDER_SEEDS
    total_full_s = sum(SUP.cost_ms(r, "full") for r in dev) / 1000.0
    total_partial_s = sum(SUP.cost_ms(r, "partial") for r in dev) / 1000.0
    total_corr = sum(1 for r in dev if r["decision"] == "manual_correction")

    res = {
        "n_dev_records": len(dev),
        "n_eval_objects": len(evc),
        "n_eval_tiles": len(refs),
        "dev_decisions": {d: sum(r["decision"] == d for r in dev) for d in SUP.RANKING_DECISIONS},
        "dev_seconds_full": total_full_s,
        "dev_seconds_partial": total_partial_s,
        "dev_timing_summary": summarize_timing(dev, forbid_mixed_schemas=False) if dev else None,
    }
    nn0, lg0 = train_models([], "full")
    ev_b0 = evaluate(evc, refs, select_all(evc, "B0_keep_original"), is_raw_vs_lr=True)
    b0_tiles = ev_b0["_tile_cims"]
    ev_rules = evaluate(evc, refs, select_all(evc, "static_rules"), baseline_tile_metrics=b0_tiles)
    ev_bf = evaluate(evc, refs, select_all(evc, "static_best_fixed", best_fixed(dev, A)), baseline_tile_metrics=b0_tiles)
    ev_st = evaluate(evc, refs, select_all(evc, "stateless_diagnostics"), baseline_tile_metrics=b0_tiles)
    ev_orc = evaluate(evc, refs, select_all(evc, "oracle"), baseline_tile_metrics=b0_tiles)
    ev_nn0 = evaluate(evc, refs, select_all(evc, "neural", nn0), baseline_tile_metrics=b0_tiles)
    ev_lg0 = evaluate(evc, refs, select_all(evc, "logistic", lg0), baseline_tile_metrics=b0_tiles)

    res["reference_lines"] = {
        "B0_keep_original": _strip_internal(ev_b0),
        "static_rules": _strip_internal(ev_rules),
        "static_best_fixed": _strip_internal(ev_bf),
        "stateless_diagnostics": _strip_internal(ev_st),
        "oracle": _strip_internal(ev_orc),
        "v3_init_neural": _strip_internal(ev_nn0),
        "v3_init_logistic": _strip_internal(ev_lg0),
    }

    # Matched human-time learning curves (unreached budgets explicitly marked status='unreached', never extrapolated!)
    curves = []
    for regime in ("full", "partial"):
        avail_s = total_full_s if regime == "full" else total_partial_s
        for B in ([0, 60, None] if quick else TIME_BUDGETS_S):
            if B is not None and B > 0 and avail_s < B:
                curves.append({
                    "regime": regime,
                    "budget_s": B,
                    "order_seed": None,
                    "status": "unreached",
                    "budget_reached": False,
                    "available_s": avail_s,
                    "n_records": len(dev),
                    "spent_s": avail_s,
                    "n_corrections": total_corr,
                    "neural": None,
                    "logistic": None,
                })
                continue
            for sd in ([None] + seeds):
                sub, spent, nc = budget_subset(dev, regime, budget_s=B, order_seed=sd)
                nn, lg = train_models(sub, regime)
                curves.append({
                    "regime": regime,
                    "budget_s": B,
                    "status": "reached",
                    "budget_reached": True,
                    "order_seed": sd,
                    "n_records": len(sub),
                    "spent_s": spent,
                    "n_corrections": nc,
                    "neural": evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"],
                    "logistic": evaluate(evc, refs, select_all(evc, "logistic", lg))["pooled"],
                })
    res["learning_curves_matched_time"] = curves

    # Feedback-efficiency at count budgets {0, 25, 50, 100, 200, all} (unreached explicitly marked!)
    eff = []
    for N in ([0, 1, None] if quick else CORRECTION_BUDGETS):
        if N is not None and N > 0 and total_corr < N:
            eff.append({
                "corrections_budget": N,
                "corrections_reached": total_corr,
                "status": "unreached",
                "budget_reached": False,
                "spent_s": None,
                "neural": None,
                "logistic": None,
            })
            continue
        sub, spent, nc = budget_subset(dev, "full", n_corrections=N)
        nn, lg = train_models(sub, "full")
        eff.append({
            "corrections_budget": N,
            "corrections_reached": nc,
            "status": "reached",
            "budget_reached": True,
            "spent_s": spent,
            "neural": evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"],
            "logistic": evaluate(evc, refs, select_all(evc, "logistic", lg))["pooled"],
        })
    res["feedback_efficiency_corrections"] = eff

    # Corrections vs approvals (distinct provenance; never calling approvals independent GT)
    corr = [r for r in dev if r["decision"] == "manual_correction"]
    appr = [r for r in dev if r["decision"] != "manual_correction"]
    base = ev_nn0["pooled"]["mean_iou"]
    cva = {}
    for name, sub in (("corrections_only", corr), ("approvals_keeps_only", appr)):
        secs = sum(SUP.cost_ms(r, "full") for r in sub) / 1000.0
        nn, lg = train_models(sub, "full")
        m = evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"]["mean_iou"]
        ml = evaluate(evc, refs, select_all(evc, "logistic", lg))["pooled"]["mean_iou"]
        cva[name] = {
            "n": len(sub),
            "seconds": secs,
            "neural_mean_iou": m,
            "logistic_mean_iou": ml,
            "neural_gain_per_hour": ((m - base) / secs * 3600.0) if (secs > 0 and m is not None and base is not None) else None,
        }
    s_c = cva["corrections_only"]["seconds"]; s_a = cva["approvals_keeps_only"]["seconds"]
    if s_c > 0 and s_a > 0:
        Bm = min(s_c, s_a); m2 = {}
        for name, sub in (("corrections_only", corr), ("approvals_keeps_only", appr)):
            s2, sp, _ = budget_subset(sub, "full", budget_s=Bm); nn, _ = train_models(s2, "full")
            m2[name] = {"seconds": sp, "neural_mean_iou": evaluate(evc, refs, select_all(evc, "neural", nn))["pooled"]["mean_iou"]}
        cva["matched_time"] = m2
    res["corrections_vs_approvals"] = cva

    # All 6 frozen RECLAIM ablations (A-F) on identical candidate sets & partitions
    nnF, lgF = train_models(dev, "full")
    nnP, lgP = train_models(dev, "partial")
    nd = train_nodiag(dev)
    ev_nnF = evaluate(evc, refs, select_all(evc, "neural", nnF), baseline_tile_metrics=b0_tiles)
    ev_nnP = evaluate(evc, refs, select_all(evc, "neural", nnP), baseline_tile_metrics=b0_tiles)
    ev_nd = evaluate(evc, refs, select_all(evc, "neural_nodiag", nd), baseline_tile_metrics=b0_tiles)
    ev_lgF = evaluate(evc, refs, select_all(evc, "logistic", lgF), baseline_tile_metrics=b0_tiles)

    res["ablations"] = {
        "full_reclaim": ev_nnF["pooled"],
        "a_no_feedback_updates": ev_nn0["pooled"],
        "b_no_full_vector_supervision": ev_nnP["pooled"],
        "c_no_candidate_diagnostics": ev_nd["pooled"],
        "d_logistic_instead_of_neural": ev_lgF["pooled"],
        "e_no_prioritized_query_selection": acquisition_replay(dev, lg0, quick),
        "f_no_adaptive_repair_selection": ev_bf["pooled"],
    }
    res["full_supervision_by_stratum"] = _strip_internal(ev_nnF)

    # Paired source-mosaic cluster bootstrap & frozen H1-H6 hypothesis evaluation
    n_mosaics = len({m["source_image"] for m in refs.values()})
    res["hypotheses_H1_H6"] = evaluate_hypotheses_h1_h6(
        ev_nnF, ev_b0, ev_bf, ev_st, ev_nn0, ev_nnP, ev_lgF, cva, n_mosaics
    )
    if arm_logs is not None:
        res["timed_protocol_arms"] = analyze_protocol_arms(arm_logs, independent_refs_by_tile=independent_arm_refs)
    return res


def acquisition_replay(dev, lg0, quick=False):
    """Leak-free replay on the real feedback pool: strategies see only predicted f (v3_init logistic); logged
    human time of a vehicle is revealed only after it is selected."""
    priv = []
    for r in dev:
        c = r["candidates"]; diag = dict(zip(c["actions"], c["diag"])); A = c["actions"]
        D = np.array([[diag[a][n] for n in DIAG_NAMES] for a in A]); p = lg0.probs(D, np.array(c["x"]))
        f = float(1 - p[A.index("keep_original")])
        priv.append({
            "id": f"{r['tile_id']}#{r['obj']}",
            "image": r["tile_id"],
            "obj": r["obj"],
            "f": f,
            "p_best": float(p.max()),
            "verified": False,
            "flagged": f >= 0.5,
            "true_cost": SUP.cost_ms(r, "full") / 1000.0,
            "wrong": poly_iou(r["original_obb"], SUP.final_geometry(r)) < TAU,
        })
    by = {p["id"]: p for p in priv}
    total = sum(p["true_cost"] for p in priv); out = {}
    for s in ACQ.STRATEGIES:
        runs = []
        for sd in ([0] if s != "random" else range(3 if quick else 20)):
            q, _, _ = ACQ.simulate_revealed(priv, s, lambda i: by[i]["true_cost"], seed=sd)
            c = 0.0; found = 0; area = 0.0
            for qid, cost in q:
                area += found * cost; c += cost; found += by[qid]["wrong"]
            nw = sum(p["wrong"] for p in priv)
            runs.append({"auc_wrong_found_norm": (area / (total * nw)) if total > 0 and nw > 0 else None})
        out[s] = {"auc_wrong_found_norm": float(np.mean([r["auc_wrong_found_norm"] or 0 for r in runs]))}
    return out


def build_eval_candidates(bucket, logdir, out, use_sam=True):
    """Generate repair candidates for ALL eligible original input objects on completed blinded reference tiles.

    CRITICAL INVARIANTS:
      * Candidates are generated strictly from original imagery, original COWC/EAGLE points, and Label Refiner
        outputs ONLY. Independent reference geometry is NEVER read or used during candidate generation,
        diagnostics, ranking, or acquisition.
      * Generates candidates for ALL eligible original input objects (including those that may turn out not to
        match any reference vehicle, e.g. duplicate or non-vehicle points).
    """
    from agent.core_v3 import AgentV3, ACTION_LIST, DS, image_condition_descriptors
    refs = load_reference(logdir, bucket)
    ag = AgentV3(bucket, "EVAL_CANDIDATES", use_sam=use_sam, pass_id="eval_candidates_never_shown")
    evc = {}
    orig_objects_by_tile = {}
    tile_descriptors = {}
    lr_unmatched = {}
    for tid, m in refs.items():
        if not m["complete"]:
            print(f"skip {tid}: blinded reference pass not complete"); continue
        t = ag.tiles[tid]
        im = ag.img(tid)
        tile_descriptors[tid] = dict(image_condition_descriptors(im), gsd_m=DS[t["ds"]]["gsd_m"], density_stratum=_density_stratum(len(t["objects"])))
        orig_objs = []
        for obj, o in enumerate(t["objects"]):
            if o["point_source"] in ("human_added", "independent_unanchored"):
                continue
            if o["point_source"] == "lr_obb_center":
                continue
            orig_objs.append({"obj": obj, "point": o["point"], "point_source": o["point_source"], "baseline_source": o["baseline_source"]})
            res_out, x, susp = ag._object_features(tid, obj, ACTION_LIST)
            evc[(tid, obj)] = {
                "actions": ACTION_LIST,
                "obbs": [res_out[a]["obb"] for a in ACTION_LIST],
                "ok": [res_out[a]["ok"] for a in ACTION_LIST],
                "diag": [res_out[a]["diag"] for a in ACTION_LIST],
                "x": x,
                "suspected_failure": susp,
                "baseline_source": o["baseline_source"],
                "point": o["point"],
                "point_source": o["point_source"],
            }
        orig_objects_by_tile[tid] = orig_objs
        lr_unmatched[tid] = [o["original_obb"] for o in t["objects"] if o["point_source"] == "lr_obb_center"]

    payload = {
        "bucket": bucket,
        "schema_version": "v3.3",
        "evc": evc,
        "orig_objects_by_tile": orig_objects_by_tile,
        "tile_descriptors": tile_descriptors,
        "lr_unmatched": lr_unmatched,
        "association_thresholds_frozen": {"gate_m": ASSOCIATION_GATE_M, "containment_buffer_px": CONTAINMENT_BUFFER_PX},
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(payload, f)
    print(f"built {len(evc)} eval candidates across {len(orig_objects_by_tile)} completed tiles -> {out}")
    return payload


def attach_q(evc, refs, orig_objects_by_tile=None, tile_descriptors=None):
    """Attach ground-truth candidate IoUs AFTER candidate generation using deterministic 1-to-1 association.

    Supports both point-free independent references (add_independent_ref) and legacy object-indexed references.
    Preserves unmatched reference vehicles, unmatched/duplicate/non-vehicle original points.
    """
    for tid, m in refs.items():
        if tile_descriptors and tid in tile_descriptors:
            m.update(tile_descriptors[tid])
        gsd_m = float(m.get("gsd_m", 0.15))
        has_points = bool(orig_objects_by_tile and tid in orig_objects_by_tile) or any(t == tid and "point" in c for (t, _), c in evc.items())
        if m.get("active_refs") and any(e.get("orig_obj") is None for e in m["active_refs"]) and (not m.get("objects") or has_points):
            # Point-free blinded reference log: deterministic 1-to-1 Hungarian association
            if orig_objects_by_tile and tid in orig_objects_by_tile:
                orig_objs = orig_objects_by_tile[tid]
            else:
                orig_objs = [{"obj": obj, "point": evc[(t, obj)]["point"], "point_source": evc[(t, obj)].get("point_source", "cowc_dot")}
                             for (t, obj) in sorted(evc) if t == tid]
            assoc = associate_points_to_references(orig_objs, m["active_refs"], gsd_m=gsd_m)
            m["point_ref_association"] = {
                "gate_m": assoc["gate_m"],
                "gate_px": assoc["gate_px"],
                "n_matched": len(assoc["matched_pairs"]),
                "n_unmatched_refs": len(assoc["unmatched_refs"]),
                "n_duplicate_orig_points": len(assoc["duplicate_orig_points"]),
                "n_non_vehicle_orig_points": len(assoc["non_vehicle_orig_points"]),
            }
            for (t, obj), c in evc.items():
                if t != tid:
                    continue
                pair = assoc["obj_to_ref"].get(obj)
                if pair is not None:
                    ref_obb = pair["ref_obb"]
                    c["matched_to_ref"] = True
                    c["ref_obb"] = ref_obb
                    c["ref_id"] = pair["ref_id"]
                    c["q"] = [poly_iou(o, ref_obb) for o in c["obbs"]]
                else:
                    c["matched_to_ref"] = False
                    c["ref_obb"] = None
                    c["ref_id"] = None
                    c["q"] = [0.0 for _ in c["obbs"]]
        else:
            # Legacy object-indexed reference records
            for (t, obj), c in evc.items():
                if t != tid:
                    continue
                ref = m["objects"].get(obj)
                if ref is not None:
                    c["matched_to_ref"] = True
                    c["ref_obb"] = ref
                    c["q"] = [poly_iou(o, ref) for o in c["obbs"]]
                else:
                    c["matched_to_ref"] = False
                    c["ref_obb"] = None
                    c["q"] = [0.0 for _ in c["obbs"]]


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
    arm_logs = load_protocol_arm_logs(a.logdir)
    result = {
        "schema_version": "v3.3",
        "FEEDBACK_KIND": "REAL human feedback (COWC)",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "timed_protocol_arms": analyze_protocol_arms(arm_logs),
        "per_eval_bucket": {},
    }
    for b in a.eval_buckets:
        refs = {t: m for t, m in load_reference(a.logdir, b).items() if m["complete"]}
        p = cache / f"eval_candidates_v3_{b}.pkl"
        if not refs or not p.exists():
            result["per_eval_bucket"][b] = {"status": "no complete blinded reference tiles / eval candidates yet"}; continue
        E = pickle.load(open(p, "rb")); evc = {k: v for k, v in E["evc"].items() if k[0] in refs}
        for t in refs:
            refs[t]["lr_unmatched"] = E["lr_unmatched"].get(t, [])
        attach_q(evc, refs, E.get("orig_objects_by_tile"), E.get("tile_descriptors"))
        result["per_eval_bucket"][b] = run(dev, evc, refs, a.quick)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({b: (v.get("ablations", {}).get("full_reclaim") if isinstance(v, dict) else v) for b, v in result["per_eval_bucket"].items()}, indent=1, default=float))
    return result


if __name__ == "__main__":
    main()
