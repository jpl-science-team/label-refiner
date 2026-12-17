"""RECLAIM v3 acquisition: tile completion is the OPERATIONAL DEFAULT; v1 union bound, v2 recovery deficit,
uncertainty, random and alpha are retained for controlled comparisons. Adds an explicit no-cost-leakage contract.

Audit of v1/v2 (point 11 of the v3 directive):
  * v1 experiments/simulate_feedback.py and v2 experiments/v2/acq_eval_v2.py select with scores computed only from
    predicted quantities (f, p_best from the current model; C_h = p_best*1 + (1-p_best)*c_manual is a PREDICTED cost).
    The oracle-derived quantities (v1: Q[qid]; v2: 'true_cost', 'correct0') are read only AFTER the query is chosen
    (cost charging, progress curves). No oracle cost or correctness entered selection in v1 or v2.
  * Residual risks found: (a) v2 records carried oracle fields ('true_cost', 'correct0') in the SAME dict passed to
    the scoring functions, so leakage was prevented only by convention, not by construction; (b) v2's AUC normaliser
    used the oracle total budget sum(true_cost) (evaluation-only, identical for all strategies); (c) v1's budget loop
    can overshoot a round budget by one query because the cost is only known afterwards (correct for revealed costs).
  v3 fixes (a) by construction: strategies only ever receive records projected onto PUBLIC_FIELDS; an oracle field
  reaching a strategy raises CostLeakError. Actual costs come from a reveal callback invoked only AFTER the query is
  selected (real GUI: the measured active_ms of the human decision). Overshoot is reported, not hidden.
"""
import numpy as np
from agent.verification.acquisition import recovery_aware_scores
from agent.verification.acquisition_v2 import recovery_deficit_scores, tile_completion_scores

DEFAULT_STRATEGY = "tile_completion"
STRATEGIES = ("tile_completion", "recovery_deficit", "union_bound", "uncertainty", "random", "alpha")
PUBLIC_FIELDS = frozenset({"id", "image", "f", "p_best", "verified", "w_image", "cluster", "compute_cost", "c_pred", "flagged", "obj"})
ORACLE_FIELDS = frozenset({"true_cost", "correct0", "actual_cost", "active_ms", "oracle", "q", "Q", "reference", "y_true", "outcome_vector"})
C_MANUAL_PRED = 4.0


class CostLeakError(RuntimeError):
    pass


def predicted_cost(p_best, c_manual=C_MANUAL_PRED):
    """Expected human cost BEFORE the query, from available information only."""
    return float(p_best) * 1.0 + (1.0 - float(p_best)) * c_manual


def public_view(recs):
    """Project records onto PUBLIC_FIELDS; raises if oracle information is passed in."""
    out = []
    for r in recs:
        bad = ORACLE_FIELDS.intersection(r.keys())
        if bad:
            raise CostLeakError(f"oracle fields {sorted(bad)} must not be visible to an acquisition strategy")
        v = {k: r[k] for k in PUBLIC_FIELDS if k in r}
        v.setdefault("c_pred", predicted_cost(v.get("p_best", 0.5)))
        v.setdefault("compute_cost", 1.0); v.setdefault("cluster", 0)
        if "w_image" not in v:
            v["w_image"] = sum(1 for x in recs if x["image"] == v["image"])
        out.append(v)
    return out


def scores(recs, strategy=DEFAULT_STRATEGY, rng=None):
    """recs: PUBLIC records only. Returns {id: score}; higher = query first."""
    assert strategy in STRATEGIES, strategy
    for r in recs:
        if ORACLE_FIELDS.intersection(r.keys()):
            raise CostLeakError(f"oracle fields reached strategy {strategy}")
    if strategy == "tile_completion":
        return tile_completion_scores(recs)
    if strategy == "recovery_deficit":
        return recovery_deficit_scores(recs, c_manual=C_MANUAL_PRED)
    if strategy == "union_bound":
        return recovery_aware_scores(recs, c_manual=C_MANUAL_PRED)
    if strategy == "uncertainty":
        return {r["id"]: r["f"] * (1 - r["f"]) for r in recs if not r["verified"]}
    if strategy == "random":
        rng = rng if rng is not None else np.random.default_rng(0)
        return {r["id"]: float(rng.random()) for r in recs if not r["verified"]}
    unv = sorted([r for r in recs if not r["verified"]], key=lambda r: (r["image"], r.get("obj", 0), r["id"]))
    return {r["id"]: float(len(unv) - n) for n, r in enumerate(unv)}


def select_next(recs, strategy=DEFAULT_STRATEGY, rng=None):
    s = scores(recs, strategy, rng)
    return max(s, key=lambda k: (s[k], k)) if s else None


def simulate_revealed(private_recs, strategy, reveal, budget=None, seed=0):
    """Leak-free loop. private_recs may hold oracle fields; strategies only see their PUBLIC projection.
    reveal(id) -> actual cost, called once per query AFTER selection. Returns (queries, total_cost, overshoot)."""
    state = {r["id"]: dict(r) for r in private_recs}
    rng = np.random.default_rng(seed)
    total, queries = 0.0, []
    while True:
        pub = public_view([{k: v for k, v in r.items() if k in PUBLIC_FIELDS} for r in state.values()])
        qid = select_next(pub, strategy, rng)
        if qid is None:
            break
        c = float(reveal(qid))
        queries.append((qid, c)); total += c
        state[qid]["verified"] = True
        if budget is not None and total >= budget:
            break
    return queries, total, (max(0.0, total - budget) if budget is not None else 0.0)
