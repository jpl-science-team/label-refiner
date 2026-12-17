#!/usr/bin/env python3
"""RECLAIM v3.1 partition-integrity audit (read-only; runs on MosaGaming with the reclaim Miniforge env).

Checks, against the REAL on-disk COWC training inventory and the frozen staged manifest:
  1. inventory re-count per source mosaic (tiles, 512-px lattice tiles, COWC dots) and per-tile label sha256 == staged manifest
  2. exact duplicate images (sha256 of every training PNG) within and ACROSS source mosaics
  3. content near-duplicates across mosaics (16x16 grey thumbnails of every lattice tile, Pearson r >= 0.995)
  4. geographic overlap between every pair of source mosaics (ORB + ratio test + RANSAC homography on 1/4-scale
     lattice mosaics; an overlap shows up as a large, geometrically consistent inlier set)
  5. allocation: every allocated tile is a lattice tile, no two allocated tiles overlap, object identities unique
  6. Vaihingen (val split = downstream detector development validation): tile / vehicle counts and cross-split duplicates
Sealed data (Potsdam, Columbus, the COWC test split, sealed EAGLE) is never listed or opened.
"""
import argparse, hashlib, json, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2

SEALED = ("potsdam", "columbus", "final_test", "/test", "\\test")
TILE = 512

def refuse(p):
    s = str(p).lower().replace("\\", "/")
    for m in ("potsdam", "columbus", "final_test"):
        if m in s:
            raise SystemExit(f"refusing sealed path: {p}")
    if s.rstrip("/").endswith("/test") or "/test/" in s:
        raise SystemExit(f"refusing sealed COWC test split: {p}")

def sha(b):
    return hashlib.sha256(b).hexdigest()

def parse(stem):
    m = re.match(r"^(.*)_patch_(\d+)_(\d+)$", stem)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else (stem, -1, -1)

def n_lines(p):
    return sum(1 for l in Path(p).read_text().splitlines() if len(l.split()) >= 3)

def thumb(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean(); n = np.linalg.norm(t)
    return (t / n) if n > 1e-3 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points-root", required=True)
    ap.add_argument("--staged-manifest", required=True)
    ap.add_argument("--val-root", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for p in (a.points_root, a.staged_manifest, a.out) + ((a.val_root,) if a.val_root else ()):
        refuse(p)
    t0 = time.time()
    man = json.loads(Path(a.staged_manifest).read_text())
    mtiles = {t["name"]: t for t in man["tiles"]}
    pr = Path(a.points_root)
    inv = defaultdict(lambda: {"tiles": 0, "lattice_tiles": 0, "dots": 0, "lattice_dots": 0})
    img_hash = {}; by_hash = defaultdict(list); label_mismatch = []; missing_in_manifest = []
    thumbs = []; lattice_imgs = defaultdict(dict)
    for lp in sorted((pr / "labels").glob("*.txt")):
        refuse(lp.name)
        mosaic, px, py = parse(lp.stem)
        b = (pr / "images" / (lp.stem + ".png")).read_bytes()
        h = sha(b); img_hash[lp.stem] = h; by_hash[h].append((lp.stem, mosaic))
        lb = lp.read_bytes()
        mt = mtiles.get(lp.stem)
        if mt is None:
            missing_in_manifest.append(lp.stem)
        elif mt["sha256_points"] != sha(lb):
            label_mismatch.append(lp.stem)
        nd = n_lines(lp)
        r = inv[mosaic]; r["tiles"] += 1; r["dots"] += nd
        lat = px >= 0 and px % TILE == 0 and py % TILE == 0
        if lat:
            r["lattice_tiles"] += 1; r["lattice_dots"] += nd
            img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            th = thumb(img)
            if th is not None:
                thumbs.append((lp.stem, mosaic, th))
            lattice_imgs[mosaic][(px, py)] = cv2.resize(img, (TILE // 4, TILE // 4), interpolation=cv2.INTER_AREA)
    inv_match = {m: (dict(v) == {k: man["inventory_by_mosaic"].get(m, {}).get(k) for k in v}) for m, v in inv.items()}
    dup_groups = [g for g in by_hash.values() if len(g) > 1]
    cross_dup = [g for g in dup_groups if len({m for _, m in g}) > 1]
    # near-duplicate thumbnails across mosaics
    T = np.stack([t for _, _, t in thumbs]); mos = np.array([m for _, m, _ in thumbs]); names = [n for n, _, _ in thumbs]
    near = []
    for i in range(0, len(T), 512):
        S = T[i:i + 512] @ T.T
        for k in range(S.shape[0]):
            j = np.where((S[k] >= 0.995) & (mos != mos[i + k]))[0]
            for jj in j:
                if i + k < jj:
                    near.append([names[i + k], names[jj], round(float(S[k, jj]), 4)])
    # geographic overlap: ORB on 1/4-scale lattice mosaics
    small = {}
    for m, d in lattice_imgs.items():
        xs = sorted({p[0] for p in d}); ys = sorted({p[1] for p in d})
        W = (max(xs) // 4) + TILE // 4; H = (max(ys) // 4) + TILE // 4
        canvas = np.zeros((H, W), np.uint8)
        for (px, py), im in d.items():
            canvas[py // 4: py // 4 + TILE // 4, px // 4: px // 4 + TILE // 4] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        small[m] = canvas
    orb = cv2.ORB_create(nfeatures=8000)
    feats = {m: orb.detectAndCompute(c, None) for m, c in small.items()}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    def match_inliers(f1, f2):
        (k1, d1), (k2, d2) = f1, f2
        good = []
        if d1 is not None and d2 is not None and len(k1) > 10 and len(k2) > 10:
            for mm in bf.knnMatch(d1, d2, k=2):
                if len(mm) == 2 and mm[0].distance < 0.75 * mm[1].distance:
                    good.append(mm[0])
        inl = 0
        if len(good) >= 8:
            P1 = np.float32([k1[g.queryIdx].pt for g in good]); P2 = np.float32([k2[g.trainIdx].pt for g in good])
            Hm, mask = cv2.estimateAffinePartial2D(P1, P2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            inl = int(mask.sum()) if mask is not None else 0
        return len(good), inl
    # positive control: two crops of the SAME mosaic that share 20% of its width (a known true overlap)
    controls = {}
    for m, c in small.items():
        W = c.shape[1]
        A, B = c[:, : int(0.6 * W)], c[:, int(0.4 * W):]
        controls[m] = match_inliers(orb.detectAndCompute(A, None), orb.detectAndCompute(B, None))[1]
    city = lambda m: m.split("_")[0]
    cross_city = []
    pairs = []
    ms = sorted(small)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            ng, inl = match_inliers(feats[ms[i]], feats[ms[j]])
            pairs.append({"a": ms[i], "b": ms[j], "same_city": city(ms[i]) == city(ms[j]), "ratio_matches": ng, "ransac_inliers": inl})
    noise = max([p["ransac_inliers"] for p in pairs if not p["same_city"]] or [0])   # different continents: physically impossible overlap
    ctrl_min = min(controls.values()) if controls else 0
    thr = max(2 * noise, int(0.2 * ctrl_min), 60)
    for p in pairs:
        p["overlap_flag"] = bool(p["ransac_inliers"] >= thr)
    # allocation checks
    alloc = man["allocation"]; at = man["allocated_tiles"]
    nonlattice = [n for v in alloc.values() for n in v if not at[n]["lattice"]]
    pos = defaultdict(list)
    for b, v in alloc.items():
        if b == "iaa_repeat":
            continue
        for n in v:
            pos[at[n]["mosaic"]].append((at[n]["patch"][0], at[n]["patch"][1], n, b))
    overl = []
    for m, L in pos.items():
        for x in range(len(L)):
            for y in range(x + 1, len(L)):
                if abs(L[x][0] - L[y][0]) < TILE and abs(L[x][1] - L[y][1]) < TILE:
                    overl.append([L[x][2], L[x][3], L[y][2], L[y][3]])
    owner = defaultdict(set)
    for b, v in alloc.items():
        for n in v:
            owner[n].add(b)
    multi = {n: sorted(s) for n, s in owner.items() if len(s) > 1}
    bad_multi = {n: s for n, s in multi.items() if set(s) - {"iaa_repeat", "cowc_reference_utah", "cowc_reference_heldout_dev_mosaics"} or "iaa_repeat" not in s}
    obj_ids = [f"{n}#{o['dot_index']}" for n in at for o in at[n]["objects"] if o.get("dot_index") is not None]
    out = {"version": "reclaim_v3_1_partition_audit", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "machine": "MosaGaming",
           "staged_manifest": str(Path(a.staged_manifest).resolve()), "staged_manifest_sha256": sha(Path(a.staged_manifest).read_bytes()),
           "points_root": str(pr.resolve()),
           "inventory_by_mosaic_on_disk": {m: dict(v) for m, v in sorted(inv.items())}, "inventory_matches_staged_manifest": inv_match,
           "n_train_tiles": len(img_hash), "label_sha_mismatch_vs_manifest": label_mismatch, "tiles_missing_in_manifest": missing_in_manifest,
           "exact_duplicate_image_groups": len(dup_groups), "exact_duplicates_across_mosaics": cross_dup[:50],
           "near_duplicate_lattice_tiles_across_mosaics": near[:200], "n_near_duplicates_across_mosaics": len(near),
           "n_lattice_thumbnails": len(thumbs),
           "geo_overlap_method": "ORB(8000)+ratio 0.75+RANSAC similarity on 1/4-scale lattice mosaics; threshold = max(2 x cross-city noise floor, 0.2 x weakest same-mosaic positive control, 60)",
           "geo_positive_controls_inliers": controls, "geo_cross_city_noise_floor_inliers": noise, "geo_flag_threshold_inliers": thr,
           "geo_overlap_pairs": pairs, "geo_overlap_flagged": [p for p in pairs if p["overlap_flag"]],
           "allocation_nonlattice_tiles": nonlattice, "allocation_overlapping_tile_pairs": overl,
           "tiles_in_multiple_buckets": multi, "tiles_in_multiple_buckets_not_iaa_repeat_of_reference": bad_multi,
           "allocated_object_ids": len(obj_ids), "allocated_object_ids_unique": len(set(obj_ids)) == len(obj_ids)}
    if a.val_root:
        vr = Path(a.val_root)
        names_all = sorted(p.stem for p in (vr / "labels").glob("*.txt"))
        vai = [n for n in names_all if "vaihingen" in n.lower()]
        other = [n for n in names_all if "vaihingen" not in n.lower()]
        vinv = defaultdict(lambda: {"tiles": 0, "lattice_tiles": 0, "dots": 0, "lattice_dots": 0}); vh = {}
        for n in vai:
            mosaic, px, py = parse(n); nd = n_lines(vr / "labels" / (n + ".txt"))
            r = vinv[mosaic]; r["tiles"] += 1; r["dots"] += nd
            if px >= 0 and px % TILE == 0 and py % TILE == 0:
                r["lattice_tiles"] += 1; r["lattice_dots"] += nd
            ip = vr / "images" / (n + ".png")
            if ip.exists():
                vh[n] = sha(ip.read_bytes())
        out["vaihingen"] = {"val_root": str(vr.resolve()), "n_label_files": len(names_all), "n_vaihingen": len(vai),
                            "n_non_vaihingen_files_not_opened": len(other), "inventory_by_mosaic": {m: dict(v) for m, v in sorted(vinv.items())},
                            "totals": {k: sum(v[k] for v in vinv.values()) for k in ("tiles", "lattice_tiles", "dots", "lattice_dots")},
                            "images_hashed": len(vh), "duplicates_with_train": sorted(set(vh.values()) & set(img_hash.values()))}
    out["runtime_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1))
    s = {k: out[k] for k in ("n_train_tiles", "exact_duplicate_image_groups", "n_near_duplicates_across_mosaics", "allocated_object_ids_unique", "runtime_s")}
    s.update(label_mismatch=len(label_mismatch), missing=len(missing_in_manifest), inv_all_match=all(inv_match.values()),
             cross_dup=len(cross_dup), geo_flagged=out["geo_overlap_flagged"], geo_thr=thr, noise=noise, controls=controls,
             same_city_pairs=[(p["a"][-12:], p["b"][-12:], p["ransac_inliers"]) for p in pairs if p["same_city"]],
             nonlattice=len(nonlattice), overlapping=len(overl), bad_multi=bad_multi, vaihingen=out.get("vaihingen", {}).get("totals"),
             vai_files=[out.get("vaihingen", {}).get(k) for k in ("n_label_files", "n_vaihingen", "n_non_vaihingen_files_not_opened", "images_hashed")],
             vai_dup=len(out.get("vaihingen", {}).get("duplicates_with_train", [])))
    print(json.dumps(s, indent=1))

if __name__ == "__main__":
    main()
