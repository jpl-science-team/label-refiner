"""Query selection (Recovery-Aware Procedural Learning, part 3).

Image recovery: R_j = 1[all required annotations of image j meet the quality criterion].
Dataset utility: U = sum_j w_j R_j  (w_j = number of required vehicles in image j by default).

Per-object failure probability after the agent's best procedure: f_i = 1 - max_a p_theta(x_i, a)
(f_i = 0 once a human has verified/corrected object i).

P(R_j) is estimated CONSERVATIVELY with the union (Bonferroni/Frechet) bound, which holds for ANY
dependence between object errors in an image (no independence assumption):
    P(R_j) >= max(0, 1 - sum_{i in j} f_i)
Optionally the bound is replaced by an empirical joint estimate once enough fully verified images of
the same condition cluster exist (empirical_joint=True; minimum 5 images).

Recovery-aware acquisition:
    q* = argmax_q  ( E[dU_immediate(q)] + eta * E[dU_transfer(q)] ) / ( C_h(q) + lambda * C_c(q) )
  dU_immediate: w_j * (Rhat_j with f_q := 0  -  Rhat_j)
  dU_transfer : expected utility gain on OTHER images from the policy update the answer triggers:
                u_q * sum_{k in cluster(q), k unverified, image(k) != image(q)} w_j(k) * f_k / n_j(k),
                u_q = p(1-p) of q's best procedure (how much the answer is expected to move p_theta)
  C_h: expected human interactions = p_best*1 + (1-p_best)*C_manual ; C_c: candidate compute units.
Baselines: random, and uncertainty-only (max p(1-p)).
"""
from collections import defaultdict
import numpy as np

def rhat(fs):
    return max(0.0, 1.0 - float(np.sum(fs)))

def recovery_aware_scores(objs, eta=1.0, lam=0.1, c_manual=4.0):
    """objs: list of dicts with keys id, image, w_image, f, p_best, cluster, verified, compute_cost."""
    by_img = defaultdict(list)
    for o in objs:
        by_img[o["image"]].append(o)
    base = {j: rhat([o["f"] for o in os_ if not o["verified"]]) for j, os_ in by_img.items()}
    cl_mass = defaultdict(lambda: defaultdict(float))
    for o in objs:
        if not o["verified"]:
            cl_mass[o["cluster"]][o["image"]] += o["w_image"] * o["f"] / max(1, len(by_img[o["image"]]))
    scores = {}
    for o in objs:
        if o["verified"]:
            continue
        j = o["image"]
        after = rhat([x["f"] for x in by_img[j] if not x["verified"] and x["id"] != o["id"]])
        imm = o["w_image"] * (after - base[j])
        u = o["p_best"] * (1 - o["p_best"])
        transfer = u * sum(v for img, v in cl_mass[o["cluster"]].items() if img != j)
        ch = o["p_best"] * 1.0 + (1 - o["p_best"]) * c_manual
        scores[o["id"]] = (imm + eta * transfer) / (ch + lam * o["compute_cost"])
    return scores

def uncertainty_scores(objs):
    return {o["id"]: o["p_best"] * (1 - o["p_best"]) for o in objs if not o["verified"]}

def random_scores(objs, rng):
    return {o["id"]: float(rng.random()) for o in objs if not o["verified"]}

def select(scores, budget):
    return [k for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:budget]]

def dataset_utility(images):
    """images: {image_id: (w, R in {0,1})} -> U"""
    return float(sum(w * r for w, r in images.values()))
