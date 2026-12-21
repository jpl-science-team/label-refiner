#!/usr/bin/env python3
"""Prepare an isolated, immutable COWC production review campaign. No inference."""
import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECLAIM = HERE.parent / "reclaim"
sys.path.insert(0, str(RECLAIM))
from staging import stage_cowc_v3 as stage

RUNS = HERE / "runs"
TEST_PREFIXES = ("Potsdam_ISPRS", "Columbus_CSUAV_AFRL")
SPLIT_PARTITIONS = {
    "train": {"cowc_dev_feedback", "cowc_eval_within_domain", "cowc_eval_cross_domain"},
    "val": {"cowc_detector_dev_val"},
}
BASE = "564d8a16d610984bd73adce3c1d9f819c9596520"
SCHEMA = "cowc-production-v1"
BUCKET = "cowc_production_review"
PROD_PARTITION = "cowc_production_only"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("Use a simple campaign name (letters, digits, hyphen, underscore).")
    p = RUNS / name
    if RUNS.is_symlink() or p.is_symlink():
        raise ValueError("Symlinked run directories are not supported.")
    return p


def partition_for(mosaic, split, canonical, authorize_test=False):
    """Original research partition label, not permission to use a research bucket."""
    if split == "test":
        if not authorize_test:
            raise PermissionError("Test production requires --authorize-test-production.")
        if any(mosaic == x or mosaic.startswith(x + "_") for x in TEST_PREFIXES):
            return "sealed_final_eval"
        raise ValueError(f"Unrecognized COWC test mosaic: {mosaic}")
    if any(marker in mosaic.lower() for marker in ("potsdam", "columbus", "final_test")):
        raise PermissionError(f"Test scene in non-test split: {mosaic}")
    hits = set()
    for name, info in canonical["partitions"].items():
        for x in info.get("source_mosaics", []):
            if mosaic == x or mosaic.startswith(x + "_"):
                hits.add(name)
    if len(hits) != 1 or next(iter(hits)) not in SPLIT_PARTITIONS[split]:
        raise ValueError(f"Unknown or mismatched original partition: {mosaic} ({split}): {hits}")
    return next(iter(hits))


def read_points(path, w, h):
    out = []
    for no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        v = line.split()
        if len(v) != 5 or float(v[0]) != 0:
            raise ValueError(f"Expected single-class YOLO point-placeholder row: {path}:{no}")
        a = list(map(float, v[1:]))
        if not all(map(math.isfinite, a)) or not all(0 <= x < 1 for x in a[:2]):
            raise ValueError(f"Invalid point: {path}:{no}")
        # Use the same coordinate precision as the evaluated v3 staging code.
        out.append([round(a[0] * w, 3), round(a[1] * h, 3)])
    return out


def read_boxes(path, w, h):
    out = []
    if path is None:
        return out
    for no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        v = line.split()
        if len(v) != 9 or float(v[0]) != 0:
            raise ValueError(f"Expected single-class 8-corner YOLO OBB: {path}:{no}")
        p = list(map(float, v[1:]))
        if not all(map(math.isfinite, p)):
            raise ValueError(f"Non-finite OBB: {path}:{no}")
        o = stage.obb8_to_xywhr(p, w, h)
        if min(o[2:4]) <= 0:
            raise ValueError(f"Degenerate OBB: {path}:{no}")
        out.append(o)
    return out


def dirs_for(root, split):
    """Accept either a split root or a dataset/needs_refinement root."""
    root = Path(root).resolve()
    return [p for p in (root / split, root) if (p / "images").is_dir() or (p / "labels").is_dir()]


def discover_rejected(roots, split):
    """Explicit rejection is a separate provenance flag, not inferred from absent labels."""
    rejected = {}
    for root in roots:
        ds = dirs_for(root, split)
        if not ds:
            raise ValueError(f"No images/ or labels/ under rejection directory: {root}")
        for d in ds:
            for p in (d / "images").glob("*.png"):
                rejected.setdefault(p.stem, [])
            for p in (d / "labels").glob("*.txt"):
                rejected.setdefault(p.stem, []).append(p)
    return rejected


def choose_box_file(accepted, rejected):
    paths = ([accepted] if accepted.is_file() else []) + list(rejected)
    if len({sha(p) for p in paths}) > 1:
        raise ValueError(f"Conflicting accepted/rejected baseline OBB files: {paths}; resolve explicitly.")
    return paths[0] if paths else None


def policy_files(source, version):
    if not re.fullmatch(r"v3_r[1-9][0-9]*", version):
        raise ValueError("Explicit updated policy version required, e.g. v3_r1.")
    p = Path(source).resolve()
    meta = p / f"{version}_meta.json"
    neural = p / f"{version}_neural.pt"
    logistic = p / f"{version}_logistic.json"
    m = json.loads(meta.read_text(encoding="utf-8"))
    if m["version"] != version or sha(neural) != m["sha256"]["neural"] or sha(logistic) != m["sha256"]["logistic"]:
        raise ValueError("Selected ranker does not match its immutable metadata hashes.")
    return {"neural": neural, "logistic": logistic, "meta": meta}


def prepare(args):
    import partitions as PART
    orig = PART.load_canonical()  # verify existing research manifest without altering it
    if args.split == "test" and not args.authorize_test_production:
        raise PermissionError("Use a separate test production campaign with --authorize-test-production.")
    dest = run_dir(args.run)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; use serve/export to resume.")
    points = Path(args.points_root).resolve() / args.split
    if not (points / "images").is_dir() or not (points / "labels").is_dir():
        raise FileNotFoundError(f"Expected original COWC point dataset at {points}/images and labels")
    lr = Path(args.baseline_root).resolve()
    baseline = lr / args.split / "labels"
    if not baseline.is_dir():
        raise FileNotFoundError(f"Expected baseline labels directory: {baseline}")
    rejected_roots = list(args.rejected_root)
    automatic = [lr / "needs_refinement", lr / args.split / "needs_refinement"]
    rejected_roots += [str(p) for p in automatic if dirs_for(p, args.split)]
    rejected = discover_rejected(rejected_roots, args.split)
    policy = policy_files(args.policy_dir, args.policy_version)
    sam = Path(args.sam_checkpoint).resolve()
    expected_sam = json.loads((RECLAIM / "configs/reclaim_config.json").read_text())["sam_checkpoint"]["sha256_expected"]
    if sha(sam) != expected_sam:
        raise ValueError("SAM checkpoint differs from evaluated SAM ViT-B.")
    tiles, skipped, missing_points = [], [], []
    for ip in sorted((points / "images").glob("*.png")):
        stem = ip.stem
        m = re.fullmatch(r"(.+)_patch_(\d+)_(\d+)", stem)
        if not m:
            raise ValueError(f"Unexpected filename: {ip}")
        mosaic, px, py = m.group(1), int(m.group(2)), int(m.group(3))
        orig_part = partition_for(mosaic, args.split, orig.data, args.authorize_test_production)
        if args.mosaic and mosaic not in args.mosaic:
            continue
        if not args.all_tiles and (px % 512 or py % 512):
            skipped.append(stem)
            continue
        lp = points / "labels" / (stem + ".txt")
        if not lp.is_file():
            missing_points.append(stem)
            continue
        w, h = stage.png_size(ip)
        if (w, h) != (512, 512):
            raise ValueError(f"Expected native 512x512 COWC patch: {ip} ({w}x{h})")
        dots = read_points(lp, w, h)
        bp = choose_box_file(baseline / lp.name, rejected.get(stem, []))
        obbs = read_boxes(bp, w, h)
        objs, nm, nd, no = stage.tile_objects(dots, obbs)
        category = ("previously_rejected" if stem in rejected else
                    "missing_baseline" if bp is None else
                    "incomplete_baseline" if nd or no else "baseline_available")
        tiles.append(dict(tile_id="cowc15__" + stem, name=stem, ds="cowc15",
                          img=str(ip.resolve()), image_sha256=sha(ip), points_label=str(lp.resolve()),
                          points_sha256=sha(lp), lr_label=str(bp.resolve()) if bp else None,
                          baseline_sha256=sha(bp) if bp else None, w=w, h=h,
                          city=mosaic.split("_")[0], source_image=mosaic, partition=PROD_PARTITION,
                          research_partition=orig_part, split=args.split, patch=[px,py],
                          density_bin=stage.density_bin(len(dots)), objects=objs, reference=None,
                          n_dots=len(dots), n_baseline=len(obbs), n_matched=nm,
                          n_missing_baseline=nd, n_unmatched_baseline=no, queue=category))
    if missing_points:
        raise ValueError(f"{len(missing_points)} images have no original point-label file, not assumed empty: {missing_points[:8]}")
    if not tiles:
        raise ValueError("No eligible tiles; check paths and mosaic selection.")
    manifest = dict(schema=SCHEMA, run=args.run, split=args.split, paper_base=BASE,
                    research_manifest_sha256=orig.sha256, test_production_authorized=bool(args.authorize_test_production),
                    policy_version=args.policy_version, policy_hashes={k:sha(v) for k,v in policy.items()},
                    sam_checkpoint=str(sam), sam_sha256=expected_sam,
                    all_overlapping_tiles=bool(args.all_tiles), overlapping_tiles_skipped=skipped,
                    rejected_roots=rejected_roots, tiles=tiles)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "policy").mkdir()
    for k,p in policy.items():
        shutil.copy2(p, dest / "policy" / p.name)
        if sha(dest / "policy" / p.name) != manifest["policy_hashes"][k]:
            raise RuntimeError("Policy snapshot changed during copy; discard incomplete campaign.")
    mp = dest / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (dest / "manifest.sha256").write_text(sha(mp) + "\n")
    print(json.dumps({"manifest":str(mp), "tiles":len(tiles), "original_dots":sum(t["n_dots"] for t in tiles),
                      "overlapping_tiles_skipped":len(skipped),
                      "queues":{k:sum(t["queue"]==k for t in tiles) for k in sorted({t["queue"] for t in tiles})}},indent=2))


def load_run(name):
    dest = run_dir(name)
    mp = dest / "manifest.json"
    digest = sha(mp)
    if digest != (dest / "manifest.sha256").read_text().strip():
        raise ValueError("Production manifest hash mismatch. Never edit an active campaign.")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m["schema"] != SCHEMA or m["run"] != name:
        raise ValueError("Invalid production campaign manifest.")
    return dest, m, digest


def verify_inputs(manifest):
    import partitions as PART
    orig = PART.load_canonical()
    if orig.sha256 != manifest["research_manifest_sha256"]:
        raise ValueError("Research partition snapshot changed; use original campaign worktree.")
    seen = set()
    for t in manifest["tiles"]:
        if t["tile_id"] in seen:
            raise ValueError("Duplicate tile identity")
        seen.add(t["tile_id"])
        orig_part = partition_for(t["source_image"], manifest["split"], orig.data, manifest["test_production_authorized"])
        if t["research_partition"] != orig_part or t["partition"] != PROD_PARTITION:
            raise ValueError("Partition identity mismatch")
        for key, digest in (("img","image_sha256"), ("points_label","points_sha256"), ("lr_label","baseline_sha256")):
            if t[key] is not None and sha(t[key]) != t[digest]:
                raise ValueError(f"Source file changed since preparation: {t[key]}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=["train","val","test"], required=True)
    p.add_argument("--points-root", required=True, help="Original COWC_Points_512 root containing train/val/test")
    p.add_argument("--baseline-root", required=True, help="Original COWC_512_VS root containing train/val/test")
    p.add_argument("--rejected-root", action="append", default=[], help="Optional existing needs_refinement root (repeatable)")
    p.add_argument("--policy-dir", required=True, help="Local v3_versions directory, read-only; snapshot copied")
    p.add_argument("--policy-version", default="v3_r1")
    p.add_argument("--sam-checkpoint", required=True)
    p.add_argument("--mosaic", action="append", help="Optional exact mosaic name (repeatable)")
    p.add_argument("--all-tiles", action="store_true", help="Include 256-stride overlapping patches; counts are not unique vehicles")
    p.add_argument("--authorize-test-production", action="store_true", help="Open original COWC test split only for isolated data production")
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
