"""RECLAIM v2 acquisition: recovery-DEFICIT (expected number of remaining incorrect annotations) + tile completion.

v1 (agent/verification/acquisition.py, retained unchanged as the union-bound baseline) estimates tile recovery
with P(R_j) >= max(0, 1 - sum_i f_i). For any tile whose expected error count sum_i f_i >= 1 - which is most dense
tiles - this bound is exactly 0 and stays 0 after a single query, so the immediate-recovery term gives no guidance.

Recovery deficit: D_j = sum_{i in j, unverified} f_i = expected number of remaining incorrect annotations on tile j.
Querying q in tile j removes f_q expected errors and moves the (Poisson) chance that tile j has no remaining error,
exp(-D_j), to exp(-(D_j - f_q)) - strictly positive for every tile, so dense tiles still rank sensibly:
    value(q) = [ f_q + n_j * ( exp(-(D_j - f_q)) - exp(-D_j) ) ] / C_h(q),   C_h = p_best*1 + (1-p_best)*c_manual
"""
import math
from collections import defaultdict

def tile_deficits(objs):
    D = defaultdict(float); N = defaultdict(int)
    for o in objs:
        N[o["image"]] += 1
        if not o["verified"]:
            D[o["image"]] += o["f"]
    return D, N

def recovery_deficit_scores(objs, c_manual=4.0):
    D, N = tile_deficits(objs)
    out = {}
    for o in objs:
        if o["verified"]:
            continue
        j = o["image"]; d = D[j]; f = o["f"]
        gain = f + N[j] * (math.exp(-(d - f)) - math.exp(-d))
        ch = o["p_best"] * 1.0 + (1 - o["p_best"]) * c_manual
        out[o["id"]] = gain / ch
    return out

def tile_completion_scores(objs, flag_thr=0.5):
    """Simple heuristic: finish the tile with the FEWEST remaining flagged (f >= thr) unverified objects first;
    highest f first inside it; when no flagged objects remain, remaining objects by f."""
    rem = defaultdict(int)
    for o in objs:
        if not o["verified"] and o["f"] >= flag_thr:
            rem[o["image"]] += 1
    out = {}
    for o in objs:
        if o["verified"]:
            continue
        r = rem.get(o["image"], 0)
        if r > 0 and o["f"] >= flag_thr:
            out[o["id"]] = 1000.0 - r + o["f"] * 1e-3 + 10.0
        else:
            out[o["id"]] = o["f"]
    return out
