#!/usr/bin/env python3
"""Grade the PRE-REGISTERED criteria (experiments/prereg_reclaim.json) from simulated_feedback_v1.json."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "experiments/results/simulated_feedback_v1.json").read_text())
R = d["runs"]
def m(v, r, f):
    return float(np.mean([f(R[v][s][r]) for s in R[v]]))
f07 = lambda x: x["poolB"]["frac_ge_0.7"]; miou = lambda x: x["poolB"]["mean_iou"]
nflag = len(d["poolB_baseline_flagged_tiles"])
out = {"FEEDBACK_KIND": d["FEEDBACK_KIND"], "n_A": d["n_A"], "n_B": d["n_B"]}
c1 = (m("B6", 4, lambda x: x["poolB_flagged_recovered"]) - m("B0", 4, lambda x: x["poolB_flagged_recovered"])) / nflag
out["C1"] = {"B6_minus_B0_flagged_recovery_pp": 100 * c1, "n_flagged_tiles": nflag, "PASS": c1 >= 0.10}
out["C2"] = {"dmean_iou": m("B6", 4, miou) - m("B0", 4, miou), "dfrac07": m("B6", 4, f07) - m("B0", 4, f07)}
out["C2"]["PASS"] = out["C2"]["dmean_iou"] >= 0.02 and out["C2"]["dfrac07"] >= 0.05
cpa = lambda v: m(v, 4, lambda x: x["human_cost_cum"]) / m(v, 4, lambda x: x["accepted_cum"])
cpa_auto = lambda v: m(v, 4, lambda x: x["human_cost_cum"]) / m(v, 4, lambda x: x["accepted_cum"] + x["poolA_unverified_auto"]["n_auto"])
out["C3"] = {"cost_per_human_verified_B6": cpa("B6"), "cost_per_human_verified_B4": cpa("B4"), "ratio": cpa("B6") / cpa("B4"),
             "secondary_counting_auto_accepts_B6": cpa_auto("B6"), "secondary_ratio": cpa_auto("B6") / cpa("B4"),
             "PASS": cpa("B6") / cpa("B4") <= 0.8, "note": "primary = human-verified annotations only; secondary counts transfer-gated auto-accepts"}
out["C4"] = {"B6_r4_minus_r0": m("B6", 4, f07) - m("B6", 0, f07), "bootstrap_ci": d["C4_bootstrap_ci_B6_r4_minus_r0"]}
out["C4"]["PASS"] = out["C4"]["B6_r4_minus_r0"] >= 0.03 and out["C4"]["bootstrap_ci"][0] > 0
seq = [m("B6", r, f07) for r in range(5)]
out["C5"] = {"B6_poolB_frac07_by_round": seq, "nondecreasing_steps": int(sum(seq[i + 1] >= seq[i] for i in range(4)))}
out["C5"]["PASS"] = out["C5"]["nondecreasing_steps"] >= 3 and out["C4"]["PASS"]
out["C6"] = {"B6_minus_B2": m("B6", 4, f07) - m("B2", 4, f07)}; out["C6"]["PASS"] = out["C6"]["B6_minus_B2"] >= 0.03
out["C7"] = {"B6_minus_B4": m("B6", 4, f07) - m("B4", 4, f07)}; out["C7"]["PASS"] = out["C7"]["B6_minus_B4"] >= 0.03
na = sum(R["B6"][s][4]["poolA_unverified_auto"]["n_auto"] + R["B6"][s][4]["poolB"]["n_auto"] for s in R["B6"])
nb = sum(R["B6"][s][4]["poolA_unverified_auto"]["auto_bad"] + R["B6"][s][4]["poolB"]["auto_bad"] for s in R["B6"])
out["C8"] = {"B6_auto_accepted": na, "B6_auto_bad_q_lt_0.5": nb, "rate": nb / na if na else 0.0, "PASS": (nb / na if na else 0.0) <= 0.05}
UA = {v: m(v, 4, lambda x: x["U_A_accepted"]) for v in ("B5", "B6", "B8")}
umax = R["B6"]["0"][4]["U_A_max"]
out["F1"] = {k: d["F1"][k] for k in ("global_best", "n_passing_clusters", "PASS", "oracle_best_of_K_success_A")}
out["F1"]["keep_original_success_A"] = d["F1"]["global_success_rates"]["keep_original"]
out["F2"] = {"U_A_recovery_aware_B6": UA["B6"], "U_A_random_B8": UA["B8"], "U_A_uncertainty_B5": UA["B5"], "U_max": umax,
             "human_cost_B6_B8_B5": [m(v, 4, lambda x: x["human_cost_cum"]) for v in ("B6", "B8", "B5")],
             "PASS": UA["B6"] >= UA["B8"] + 0.05 * umax and UA["B6"] >= UA["B5"]}
out["self_improvement_supported"] = out["C4"]["PASS"] and out["C5"]["PASS"] and (out["C6"]["PASS"] or out["C7"]["PASS"])
(ROOT / "experiments/results/criteria_evaluation_v1.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, v if not isinstance(v, dict) else {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
