#!/usr/bin/env python3
"""RECLAIM v3: build the FROZEN initial policy (v3_init) - no evaluation is run here.

Fits NeuralRankerV3 (seed 0, frozen v2 neural_no_aux hyper-parameters) and the feature-matched logistic model on ALL
462 objects of the 3 authorized EAGLE dev source images, using the IDENTICAL v2 candidates and their SIMULATED complete
geometry (EAGLE human OBBs). This only re-uses the existing v2 cache; it is not a new simulated experiment and produces
no result. Outputs (committed, immutable):
  agent/policy/v3/v3_init_neural.pt, agent/policy/v3/v3_init_logistic.json,
  agent/policy/v3/eagle_init_training_set.npz (features + IoU targets, so the PC can refit without the gitignored cache)
"""
import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
torch.set_num_threads(8)
from evaluation.metrics import poly_iou
from agent.diagnosis.candidate_diagnostics import DIAG_NAMES
from agent.policy.neural_ranker_v3 import NeuralRankerV3, FeatureMatchedLogistic, features_v3
from agent.tools.library import ACTIONS as LIB_ACTIONS

OUT = ROOT / "agent/policy/v3"

def main():
    D = pickle.load(open(ROOT / "experiments/cache/candidates_v2_eagle25.pkl", "rb")); objs = D["objs"]
    oracle = json.load(open(ROOT / "experiments/cache/oracle_reference_v2_SIMULATION_ONLY.json"))
    actions = list(objs[0]["candidates"].keys())
    assert actions == list(LIB_ACTIONS), "candidate order must equal agent.tools.library.ACTIONS"
    Fs, Ys, Dms, Xs = [], [], [], []
    for o in objs:
        diag = {a: o["candidates"][a]["diag"] for a in actions}
        Fs.append(features_v3(diag, o["x"], actions))
        Ys.append([poly_iou(o["candidates"][a]["obb"], oracle[o["id"]]) for a in actions])
        Dms.append(np.array([[diag[a][n] for n in DIAG_NAMES] for a in actions])); Xs.append(np.array(o["x"], float))
    Fs, Ys = np.array(Fs, np.float32), np.array(Ys, np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "eagle_init_training_set.npz", F=Fs, Y=Ys, D=np.array(Dms, np.float32), X=np.array(Xs, np.float32),
                        actions=np.array(actions), source_image=np.array([o["source_image"] for o in objs]),
                        note=np.array("SIMULATED supervision: EAGLE human OBBs of the 3 authorized dev source images (v2 cache)"))
    nr = NeuralRankerV3(seed=0, version="v3_init").fit(Fs, Ys)
    h1 = nr.save(OUT / "v3_init_neural.pt")
    lg = FeatureMatchedLogistic(actions, version="v3_init_logistic").fit(Dms, Xs, full_vectors=list(Ys))
    h2 = lg.save(OUT / "v3_init_logistic.json")
    h3 = hashlib.sha256((OUT / "eagle_init_training_set.npz").read_bytes()).hexdigest()
    from agent.policy.neural_ranker_v3 import V3_EXCLUDED_DIAG, V3_EXCLUDED_DESC
    meta = {"excluded_features": {"diagnostics": list(V3_EXCLUDED_DIAG), "descriptors": list(V3_EXCLUDED_DESC)}, "n_objects": len(objs), "K": len(actions), "actions": actions, "feature_dim": int(Fs.shape[2]),
            "sha256": {"v3_init_neural.pt": h1, "v3_init_logistic.json": h2, "eagle_init_training_set.npz": h3},
            "supervision": "SIMULATED complete geometry (EAGLE human OBBs), 3 authorized dev source images; no COWC data",
            "domain_note": "EAGLE 25 cm vs COWC 15 cm: some object descriptors are pixel-scaled; v3_init is a cold-start prior only"}
    (OUT / "v3_init_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["sha256"]))

if __name__ == "__main__":
    main()
