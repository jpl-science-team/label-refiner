"""Procedural memory: which repair procedure works under which condition, and how far that evidence has
been validated. Status per (condition, procedure):

  uncertain            no success yet, or success rate < 0.5
  single_instance      exactly one success
  repeated_condition   >= 3 successes, success rate >= 0.6, but all on ONE source image
  transfer_validated   >= 2 successes on EACH of >= 2 distinct source images, overall success rate >= 0.6

Only transfer_validated procedures may be applied without a human look (auto-accept), and only when
p_theta >= the auto-accept threshold. Nothing is propagated to unrelated images otherwise.
Also provides k-NN retrieval of prior experiences for the GUI ('prior relevant experiences').
"""
from collections import defaultdict
import numpy as np

def procedure_table(experiences, tau=0.70):
    stats = defaultdict(lambda: {"succ": 0, "n": 0, "by_img": defaultdict(int)})
    for e in experiences:
        cond = e.get("human_failure_category") or e.get("suspected_failure") or "unknown"
        ov = e.get("outcome_vector")
        if isinstance(ov, dict) and ov:
            for a, q in ov.items():
                s = stats[(cond, a)]; s["n"] += 1
                if q >= tau:
                    s["succ"] += 1; s["by_img"][e["source_image"]] += 1
        elif e.get("shown_action") and e.get("shown_success") is not None:
            s = stats[(cond, e["shown_action"])]; s["n"] += 1
            if e["shown_success"]:
                s["succ"] += 1; s["by_img"][e["source_image"]] += 1
    out = {}
    for (cond, a), s in stats.items():
        rate = s["succ"] / s["n"] if s["n"] else 0.0
        imgs_ok = [k for k, v in s["by_img"].items() if v >= 2]
        if s["succ"] >= 4 and len(imgs_ok) >= 2 and rate >= 0.6:
            st = "transfer_validated"
        elif s["succ"] >= 3 and rate >= 0.6:
            st = "repeated_condition"
        elif s["succ"] == 1:
            st = "single_instance"
        else:
            st = "uncertain"
        out[f"{cond} | {a}"] = {"condition": cond, "action": a, "successes": s["succ"], "n": s["n"], "rate": rate,
                                 "source_images_with_2plus": len(imgs_ok), "status": st}
    return out

def can_auto_accept(table, condition, action, p, threshold):
    r = table.get(f"{condition} | {action}")
    return bool(r and r["status"] == "transfer_validated" and p >= threshold)

def knn_experiences(experiences, x, vec_fn, k=3):
    rows = [e for e in experiences if isinstance(e.get("descriptors"), dict)]
    if not rows:
        return []
    X = np.array([vec_fn(e["descriptors"]) for e in rows])
    d = np.linalg.norm(X - np.asarray(x)[None], axis=1)
    return [(float(d[i]), rows[i]) for i in np.argsort(d)[:k]]

def kmeans(X, k=6, seed=0, iters=50):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), size=min(k, len(X)), replace=False)].copy()
    for _ in range(iters):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(len(C))])
        if np.allclose(newC, C):
            break
        C = newC
    return C, lab

def assign(C, X):
    return np.argmin(((np.asarray(X)[:, None] - C[None]) ** 2).sum(-1), 1)
