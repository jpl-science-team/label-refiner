#!/usr/bin/env python3
"""RECLAIM v3 COWC staging (self-contained: stdlib + numpy + scipy; runs on MosaGaming with the reclaim Miniforge env).

Stages the AUTHORIZED COWC TRAINING imagery IN PLACE (nothing is copied):
  points  : <COWC_Points_512>/train/{images,labels}   original COWC dots as YOLO 'cls cx cy w h' placeholders
  LR OBBs : <datasets_refined>/COWC_512_<VARIANT>/train/labels   existing Label Refiner outputs (default VS = the
            DINO->SAM->OBB pipeline whose labels are byte-identical to datasets_refined/yolo_obb/VS, i.e. the labels
            the detectors were trained on)
and writes manifests/cowc_v3_staged_manifest.json with
  * a per-tile inventory (city, source mosaic, patch offset, #dots, #LR boxes, #matched, sha256 of both label files),
  * a per-mosaic / per-city inventory (tiles, non-overlapping lattice tiles, dots = estimated vehicles),
  * the FROZEN single-campaign annotation allocation (seeded; tiles are mutually non-overlapping across all buckets),
  * for every allocated tile the full object list: original COWC dot (point_source='cowc_dot', NEVER modified),
    the matched LR OBB (or a placeholder when the Label Refiner dropped the dot) and unmatched LR boxes.
Sealed scenes (Potsdam, Columbus, final_test) are refused; the test/ and val/ splits are never listed.
"""
import argparse, hashlib, json, math, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

SEALED = ("potsdam", "columbus", "final_test")
CITIES = {"toronto": "Toronto_ISPRS", "selwyn": "Selwyn_LINZ", "utah": "Utah_AGRC"}
TILE = 512
GSD_M = 0.15
CAR_LEN_PX = 4.5 / GSD_M            # 30 px
MATCH_GATE_PX = 0.75 * CAR_LEN_PX   # dot <-> LR box centre gate (22.5 px)
PLACEHOLDER_PX = 32                 # COWC_Points_512 placeholder size (0.0625 * 512)
SEED = 20261217

def refuse(p):
    s = str(p).lower()
    for m in SEALED:
        if m in s:
            raise SystemExit(f"refusing sealed path: {p}")

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def png_size(p):
    with open(p, "rb") as f:
        h = f.read(24)
    return int.from_bytes(h[16:20], "big"), int.from_bytes(h[20:24], "big")

def parse_name(stem):
    m = re.match(r"^(.*)_patch_(\d+)_(\d+)$", stem)
    mosaic, a, b = (m.group(1), int(m.group(2)), int(m.group(3))) if m else (stem, -1, -1)
    city = next((v for k, v in CITIES.items() if k in stem.lower()), None)
    return city, mosaic, a, b

def read_dots(p, w, h):
    out = []
    for line in Path(p).read_text().splitlines():
        v = line.split()
        if len(v) >= 3:
            out.append([round(float(v[1]) * w, 3), round(float(v[2]) * h, 3)])
    return out

def obb8_to_xywhr(v, w, h):
    P = np.array(v, float).reshape(4, 2) * [w, h]
    e1, e2 = P[1] - P[0], P[2] - P[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    c = P.mean(0)
    if l1 >= l2:
        L, W, th = l1, l2, math.atan2(e1[1], e1[0])
    else:
        L, W, th = l2, l1, math.atan2(e2[1], e2[0])
    th = (th + math.pi / 2) % math.pi - math.pi / 2
    return [round(float(c[0]), 3), round(float(c[1]), 3), round(L, 3), round(W, 3), round(th, 5)]

def read_obbs(p, w, h):
    out = []
    if not Path(p).exists():
        return None
    for line in Path(p).read_text().splitlines():
        v = line.split()
        if len(v) >= 9:
            out.append(obb8_to_xywhr([float(x) for x in v[1:9]], w, h))
    return out

def match_dots(dots, obbs):
    if not dots or not obbs:
        return [], list(range(len(dots))), list(range(len(obbs)))
    D = np.array([[math.hypot(d[0] - o[0], d[1] - o[1]) for o in obbs] for d in dots])
    ri, ci = linear_sum_assignment(D)
    pairs = [(int(i), int(j), float(D[i, j])) for i, j in zip(ri, ci) if D[i, j] <= MATCH_GATE_PX]
    md = {i for i, _, _ in pairs}; mo = {j for _, j, _ in pairs}
    return pairs, [i for i in range(len(dots)) if i not in md], [j for j in range(len(obbs)) if j not in mo]

def density_bin(n):
    return "sparse(<10)" if n < 10 else ("medium(10-39)" if n < 40 else "dense(>=40)")

def tile_objects(dots, obbs):
    pairs, ud, uo = match_dots(dots, obbs)
    objs = []
    byd = {i: (j, dist) for i, j, dist in pairs}
    for i, d in enumerate(dots):
        if i in byd:
            j, dist = byd[i]
            objs.append({"point": d, "point_source": "cowc_dot", "dot_index": i, "lr_index": j, "original_obb": obbs[j],
                         "baseline_source": "lr_matched", "dot_to_lr_center_px": round(dist, 3)})
        else:
            objs.append({"point": d, "point_source": "cowc_dot", "dot_index": i, "lr_index": None,
                         "original_obb": [d[0], d[1], float(PLACEHOLDER_PX), float(PLACEHOLDER_PX), 0.0],
                         "baseline_source": "lr_dropped_placeholder"})
    for j in uo:
        o = obbs[j]
        objs.append({"point": [o[0], o[1]], "point_source": "lr_obb_center", "dot_index": None, "lr_index": j,
                     "original_obb": o, "baseline_source": "lr_unmatched_obb"})
    return objs, len(pairs), len(ud), len(uo)

ALLOCATION = {
    # bucket: {mosaic-role: tiles per mosaic}; roles resolved below. Quotas frozen BEFORE any annotation.
    "pilot_usability": {"feedback_mosaics": 2},            # excluded from every formal evaluation / learning curve
    "cowc_feedback_pool": {"feedback_mosaics": 25},        # dev_feedback (agent proposals shown, policy updated)
    "cowc_reference_heldout_dev_mosaics": {"heldout_dev_mosaics": 10},   # blinded reference, Toronto/Selwyn mosaics never used for feedback
    "cowc_reference_utah": {"utah_mosaics": 6},            # blinded reference, fresh city
    "iaa_repeat": {"from_reference": 12},                  # repeated subset of reference tiles (second, separately logged pass)
}

def allocate(tiles, mosaics_by_city, rng):
    # role assignment (frozen, seeded): per dev city ONE source mosaic is drawn at random and held out from feedback
    roles = {"feedback_mosaics": [], "heldout_dev_mosaics": [], "utah_mosaics": sorted(mosaics_by_city.get("Utah_AGRC", []))}
    for city in ("Toronto_ISPRS", "Selwyn_LINZ"):
        ms = sorted(mosaics_by_city.get(city, []))
        held = ms[int(rng.integers(len(ms)))]
        roles["heldout_dev_mosaics"].append(held); roles["feedback_mosaics"] += [m for m in ms if m != held]
    lattice = defaultdict(list)
    for t in tiles:
        if t["lattice"] and t["n_dots"] >= 1:
            lattice[t["mosaic"]].append(t)
    used = set(); alloc = {}
    def draw(mosaic, k, bucket):
        cand = [t for t in lattice[mosaic] if t["name"] not in used]
        # stratify by density bin so sparse / medium / dense scenes are all represented
        by = defaultdict(list)
        for t in cand:
            by[t["density_bin"]].append(t)
        for b in by:
            rng.shuffle(by[b])
        out, bins = [], sorted(by)
        while len(out) < k and any(by[b] for b in bins):
            for b in bins:
                if by[b] and len(out) < k:
                    out.append(by[b].pop())
        for t in out:
            used.add(t["name"])
        return [t["name"] for t in out]
    for bucket in ("cowc_reference_utah", "cowc_reference_heldout_dev_mosaics", "pilot_usability", "cowc_feedback_pool"):
        (role, k), = ALLOCATION[bucket].items()
        alloc[bucket] = [n for m in roles[role] for n in draw(m, k, bucket)]
    ref = alloc["cowc_reference_utah"] + alloc["cowc_reference_heldout_dev_mosaics"]
    idx = rng.permutation(len(ref))[:ALLOCATION["iaa_repeat"]["from_reference"]]
    alloc["iaa_repeat"] = sorted(ref[i] for i in idx)
    return roles, alloc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points-root", required=True, help="COWC_Points_512/train")
    ap.add_argument("--refined-root", required=True, help="datasets_refined (contains COWC_512_<VARIANT>/train/labels)")
    ap.add_argument("--variant", default="VS")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for p in (a.points_root, a.refined_root, a.out):
        refuse(p)
    pr = Path(a.points_root); assert pr.name == "train", "only the TRAIN split is authorized"
    lr_dir = Path(a.refined_root) / f"COWC_512_{a.variant}" / "train" / "labels"
    variants = sorted(p.name.replace("COWC_512_", "") for p in Path(a.refined_root).glob("COWC_512_*") if (p / "train" / "labels").is_dir())
    t0 = time.time(); tiles = []; mosaics_by_city = defaultdict(set)
    for lp in sorted((pr / "labels").glob("*.txt")):
        refuse(lp.name)
        city, mosaic, px, py = parse_name(lp.stem)
        if city is None:
            raise SystemExit(f"unexpected non-training city tile: {lp.name}")
        ip = pr / "images" / (lp.stem + ".png")
        w, h = png_size(ip)
        dots = read_dots(lp, w, h); obbs = read_obbs(lr_dir / lp.name, w, h)
        _, nm, nud, nuo = tile_objects(dots, obbs or []) if obbs is not None else (None, 0, len(dots), 0)
        tiles.append({"name": lp.stem, "city": city, "mosaic": mosaic, "patch": [px, py], "w": w, "h": h,
                      "lattice": px >= 0 and px % TILE == 0 and py % TILE == 0, "n_dots": len(dots),
                      "n_lr": None if obbs is None else len(obbs), "n_matched": nm, "n_dots_unmatched": nud, "n_lr_unmatched": nuo,
                      "density_bin": density_bin(len(dots)), "sha256_points": sha(lp),
                      "sha256_lr": sha(lr_dir / lp.name) if obbs is not None else None})
        mosaics_by_city[city].add(mosaic)
    inv = defaultdict(lambda: {"tiles": 0, "lattice_tiles": 0, "dots": 0, "lattice_dots": 0, "lr_boxes": 0, "lr_dropped_dots": 0, "city": None})
    for t in tiles:
        r = inv[t["mosaic"]]; r["city"] = t["city"]; r["tiles"] += 1; r["dots"] += t["n_dots"]; r["lr_boxes"] += t["n_lr"] or 0
        r["lr_dropped_dots"] += t["n_dots_unmatched"]
        if t["lattice"]:
            r["lattice_tiles"] += 1; r["lattice_dots"] += t["n_dots"]
    city_inv = defaultdict(lambda: defaultdict(int))
    for m, r in inv.items():
        for k in ("tiles", "lattice_tiles", "dots", "lattice_dots", "lr_boxes", "lr_dropped_dots"):
            city_inv[r["city"]][k] += r[k]
        city_inv[r["city"]]["mosaics"] += 1
    rng = np.random.default_rng(SEED)
    roles, alloc = allocate(tiles, mosaics_by_city, rng)
    byname = {t["name"]: t for t in tiles}
    allocated = {}
    for bucket, names in alloc.items():
        for n in names:
            if n in allocated:
                continue
            t = byname[n]
            lp = pr / "labels" / (n + ".txt")
            objs, *_ = tile_objects(read_dots(lp, t["w"], t["h"]), read_obbs(lr_dir / (n + ".txt"), t["w"], t["h"]) or [])
            allocated[n] = dict(t, img=str((pr / "images" / (n + ".png")).resolve()), points_label=str(lp.resolve()),
                                lr_label=str((lr_dir / (n + ".txt")).resolve()), objects=objs)
    man = {"version": "cowc_v3_staged_manifest", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "seed": SEED,
           "authorized_split": "COWC_Points_512/train = Toronto_ISPRS, Selwyn_LINZ, Utah_AGRC (Label Refiner 00pure_geographic_splitter)",
           "sealed_never_listed": ["COWC test split (Potsdam_ISPRS, Columbus_CSUAV_AFRL)", "COWC val (Vaihingen) not used", "all sealed EAGLE imagery"],
           "points_root": str(pr.resolve()), "lr_variant": a.variant, "lr_labels_dir": str(lr_dir.resolve()), "lr_variants_available": variants,
           "gsd_m": GSD_M, "tile_px": TILE, "patch_stride_px": 256, "overlap_note": "patch offsets are multiples of 256 px with 512 px tiles -> neighbouring tiles overlap 50%; only the 512-px lattice (offset % 512 == 0) is non-overlapping and only lattice tiles are allocated",
           "point_source_schema": {"cowc_dot": "original COWC ground-truth dot (NOT guaranteed exact car centre); preserved verbatim from the points label file",
                                    "lr_obb_center": "centre of a Label Refiner box with no COWC dot within the gate (possible duplicate / false positive)",
                                    "eagle_box_center": "exact centre of the EAGLE expert OBB (used only in the EAGLE simulations)"},
           "match_gate_px": MATCH_GATE_PX, "runtime_s": round(time.time() - t0, 1),
           "inventory_by_city": {c: dict(v) for c, v in city_inv.items()}, "inventory_by_mosaic": {m: dict(r) for m, r in sorted(inv.items())},
           "roles": roles, "allocation": alloc, "allocated_tiles": allocated, "tiles": tiles}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(man, separators=(",", ":")))
    print(json.dumps({"tiles": len(tiles), "inventory_by_city": man["inventory_by_city"], "roles": roles,
                      "allocation": {b: len(v) for b, v in alloc.items()},
                      "allocated_dots": {b: sum(byname[n]["n_dots"] for n in v) for b, v in alloc.items()},
                      "runtime_s": man["runtime_s"]}, indent=1))
    print("MOSAICS", json.dumps({m: [r["city"], r["tiles"], r["lattice_tiles"], r["dots"], r["lattice_dots"], r["lr_dropped_dots"]] for m, r in sorted(inv.items())}))

if __name__ == "__main__":
    main()
