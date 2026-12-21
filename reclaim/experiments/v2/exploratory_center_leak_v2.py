#!/usr/bin/env python3
"""EXPLORATORY (NOT pre-registered; added after seeing ranking_v2.json). Sensitivity check for a known caveat:
EAGLE label points are the CENTRES of the human OBBs, so centre-consistency features may carry reference information
that real COWC dots (approximate human clicks) would not. Re-runs the neural ranker and logistic+diag with
center_to_point and center_to_mask removed. Results are reported as exploratory only; criteria are unchanged."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/v2"))
import rank_eval_v2 as RV
from agent.policy.neural_ranker import NeuralRanker
from agent.diagnosis.candidate_diagnostics import DIAG_NAMES

DROP = [DIAG_NAMES.index("center_to_point"), DIAG_NAMES.index("center_to_mask")]
KEEP = [i for i in range(len(DIAG_NAMES)) if i not in DROP]

def feats(o):
    Dm = RV.diag_mat(o)[:, KEEP]; oh = np.eye(RV.K); x = np.tile(np.array(o["x"], float), (RV.K, 1))
    return np.hstack([Dm, Dm - Dm.mean(0, keepdims=True), oh, x])

res = {"note": __doc__, "neural_ranker_no_center": [], "seeds": RV.SEEDS}
qs = {s: {} for s in RV.SEEDS}
for f in RV.FOLDS:
    held = f["eval_source_image"]
    dev = [o for o in RV.OBJS if o["source_image"] != held]; ev = [o for o in RV.OBJS if o["source_image"] == held]
    Fs = np.stack([feats(o) for o in dev]); Ys = np.stack([RV.Q[o["id"]] for o in dev])
    for s in RV.SEEDS:
        nr = NeuralRanker(seed=s).fit(Fs, Ys)
        for o in ev:
            sc, _, _ = nr.predict(feats(o)); qs[s][o["id"]] = RV.Q[o["id"]][int(np.argmax(sc))]
vals = [np.array(list(d.values())) for d in qs.values()]
res["pooled"] = {"mean_iou": float(np.mean([v.mean() for v in vals])), "ge_0.7": float(np.mean([(v >= 0.7).mean() for v in vals])),
                 "mean_iou_sd": float(np.std([v.mean() for v in vals]))}
json.dump(res, open(ROOT / "experiments/results_v2/exploratory_center_leak_v2.json", "w"), indent=1)
print(json.dumps(res["pooled"]))
