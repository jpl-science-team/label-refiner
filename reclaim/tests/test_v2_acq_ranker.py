"""v2 Step 3 (acquisition) and Step 4 (candidate diagnostics, neural ranker)."""
import math
import cv2, numpy as np, pytest
from agent.verification.acquisition import recovery_aware_scores, rhat
from agent.verification.acquisition_v2 import recovery_deficit_scores, tile_completion_scores
from agent.diagnosis.candidate_diagnostics import candidate_diagnostics, TileGradients, stateless_diagnostic_scores, DIAG_NAMES
from agent.policy.neural_ranker import NeuralRanker

def recs(fs_by_tile):
    out = []
    for t, fs in fs_by_tile.items():
        for k, f in enumerate(fs):
            out.append({"id": f"{t}#{k}", "image": t, "w_image": len(fs), "f": f, "p_best": 0.6, "cluster": 0, "verified": False, "compute_cost": 1.0})
    return out

def test_union_bound_collapses_on_dense_tile_but_deficit_does_not():
    r = recs({"dense": [0.5] * 6 + [0.9], "small": [0.3, 0.2]})
    assert rhat([x["f"] for x in r if x["image"] == "dense"]) == 0.0
    ub = recovery_aware_scores(r, eta=0.0)       # immediate term only
    assert all(ub[x["id"]] == 0.0 for x in r if x["image"] == "dense")
    rd = recovery_deficit_scores(r)
    assert all(rd[x["id"]] > 0 for x in r)
    assert rd["dense#6"] > rd["dense#0"]            # higher expected error first inside the dense tile

def test_deficit_value_formula():
    r = recs({"t": [0.4, 0.1]})
    rd = recovery_deficit_scores(r)
    D = 0.5; ch = 0.6 + 0.4 * 4
    assert rd["t#0"] == pytest.approx((0.4 + 2 * (math.exp(-(D - 0.4)) - math.exp(-D))) / ch)

def test_tile_completion_prefers_fewest_flagged():
    r = recs({"a": [0.9, 0.8, 0.7], "b": [0.9, 0.1, 0.1]})
    s = tile_completion_scores(r)
    assert max(s, key=s.get) == "b#0"

def synth():
    img = np.full((128, 128, 3), 40, np.uint8)
    cv2.rectangle(img, (44, 56), (83, 71), (220, 220, 220), -1)   # a 40 x 16 px bright "car", centre (63.5, 63.5)
    return img

def test_candidate_diagnostics_separate_good_and_bad_candidates():
    img = synth(); gr = TileGradients(img)
    good = [63.5, 63.5, 40, 16, 0.0]; wide = [63.5, 63.5, 40, 30, 0.0]; rot = [63.5, 63.5, 40, 16, 0.7]
    nb = [[63.5, 85.0, 40, 16, 0.0]]
    D = {}
    for name, c in (("good", good), ("wide", wide), ("rot", rot)):
        D[name], _ = candidate_diagnostics(c, True, good, (63.5, 63.5), nb, [[63.5, 85.0]], 0.1125, 40, gr, img.shape)
        assert set(D[name]) == set(DIAG_NAMES)
    assert D["good"]["boundary_ratio"] > D["wide"]["boundary_ratio"] and D["good"]["boundary_ratio"] > D["rot"]["boundary_ratio"]
    assert D["wide"]["nb_max_iou"] > D["good"]["nb_max_iou"]
    assert D["good"]["center_to_point"] == pytest.approx(0.0)
    assert D["good"]["implausibility"] < D["wide"]["implausibility"]
    s = stateless_diagnostic_scores(D)
    assert max(s, key=s.get) == "good"

def test_neural_ranker_learns_relative_order():
    rng = np.random.default_rng(0)
    N, K, d = 200, 6, 5
    F = rng.normal(size=(N, K, d)).astype(np.float32)
    Y = 1 / (1 + np.exp(-2 * F[..., 0]))                # quality driven by feature 0
    nr = NeuralRanker(seed=0, epochs=200).fit(F[:150], Y[:150])
    hits = 0
    for i in range(150, 200):
        s, ih, ps = nr.predict(F[i])
        hits += int(np.argmax(s) == np.argmax(Y[i]))
        assert ih.shape == (K,) and np.all((ps >= 0) & (ps <= 1))
    assert hits / 50 >= 0.7
