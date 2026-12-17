"""Load a standard Label Refiner OUTPUT directory directly (primary RECLAIM v2 COWC workflow).

Workflow (replaces the old manual inspection that produced needs_refinement folders):
  1. run the unchanged Label Refiner on authorized COWC TRAINING tiles (Toronto / Selwyn / Utah):
       python scripts/refine_labels.py <in_dir> <out_dir> ...      (writes out_dir/images, out_dir/labels, refinement_report.csv)
  2. open the RECLAIM GUI on that output directly:
       python gui/server.py --lr-output-dir <out_dir> --gsd-cm 15
No copying, no sorting into needs_refinement: images are read in place, labels are YOLO-OBB
'cls x1 y1 ... x4 y4' (normalized). A historical needs_refinement/<split> folder has the same layout and can be
opened the same way, but it is optional.

Safety: any path / file name containing a sealed marker (Potsdam, Columbus, final_test) is refused.
Partitions (v3.1): resolved per SOURCE MOSAIC from manifests/canonical_partitions.json (partitions.py), never per city.
Only cowc_dev_feedback mosaics can be opened for feedback; Vaihingen (cowc_detector_dev_val) only read-only with
--allow-val; independent annotation-evaluation mosaics (Toronto 03747, Selwyn LEFT 0004, Utah) are REFUSED so the
annotator never sees agent proposals on reference imagery; unknown / sealed / pending sources fail closed.
"""
import csv, hashlib, json, re, time
from pathlib import Path
import cv2

SEALED_MARKERS = ("potsdam", "columbus", "final_test")
CITY_PARTITION = {"toronto": "cowc_dev_feedback", "selwyn": "cowc_dev_feedback", "utah": "cowc_eval_fresh", "vaihingen": "cowc_val_readonly"}
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

class SealedDataError(RuntimeError):
    pass

def assert_not_sealed(p):
    s = str(p).lower()
    for m in SEALED_MARKERS:
        if m in s:
            raise SealedDataError(f"refusing sealed data path: {p}")

def source_of(stem):
    """Source mosaic = tile name without its trailing tile coordinates / patch suffix."""
    s = re.sub(r"(_patch)?[_-]\d+[_-]\d+$", "", stem)
    return s or stem

def city_of(stem):
    low = stem.lower()
    for c in CITY_PARTITION:
        if c in low:
            return c
    return None

def obb8_to_xywhr(vals, w, h):
    import numpy as np, math
    from reclaim_io import canon
    pts = np.array(vals, np.float32).reshape(4, 2) * np.array([w, h], np.float32)
    (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
    return canon([cx, cy, a, b, math.radians(ang)])

def load_lr_output_dir(root, gsd_cm=15.0, ds_key=None, allow_val=False):
    root = Path(root).resolve()
    assert_not_sealed(root)
    img_dir, lbl_dir = root / "images", root / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(f"{root} must contain images/ and labels/ (Label Refiner output layout)")
    ds_key = ds_key or f"lrdir{int(round(gsd_cm))}"
    report = {}
    rp = root / "refinement_report.csv"
    if rp.exists():
        for r in csv.DictReader(open(rp)):
            report.setdefault(r.get("image"), []).append(r)
    tiles = {}
    skipped = []
    for ip in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
        assert_not_sealed(ip.name)
        lp = lbl_dir / (ip.stem + ".txt")
        if not lp.exists():
            skipped.append(ip.name); continue
        im = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
        if im is None:
            skipped.append(ip.name); continue
        h, w = im.shape[:2]
        obbs = []
        for line in lp.read_text().splitlines():
            v = line.split()
            if len(v) >= 9:
                obbs.append(obb8_to_xywhr([float(x) for x in v[1:9]], w, h))
            elif len(v) == 5:   # point / placeholder label that was never refined: axis-aligned box at the point
                cx, cy, bw, bh = float(v[1]) * w, float(v[2]) * h, float(v[3]) * w, float(v[4]) * h
                from reclaim_io import canon
                obbs.append(canon([cx, cy, bw, bh, 0.0]))
        rows = sorted(report.get(ip.name, []), key=lambda r: int(r.get("box", 0)))
        if len(rows) != len(obbs):
            rows = [{"box": str(k), "source": "lr_output", "low_similarity": "0"} for k in range(len(obbs))]
        city = city_of(ip.stem)
        from partitions import load_canonical, PartitionViolation
        part = load_canonical().partition_of(ip.stem)
        if part not in ("cowc_dev_feedback", "cowc_detector_dev_val"):
            raise PartitionViolation(f"{ip.name}: partition {part} cannot be opened in the Label Refiner output workbench")
        tid = f"{ds_key}__{ip.stem}"
        tiles[tid] = {"tile_id": tid, "ds": ds_key, "img": str(ip), "size": max(w, h), "w": w, "h": h,
                      "points": [[o[0], o[1]] for o in obbs], "baseline_obbs": obbs, "report": rows, "gt": None,
                      "source_image": source_of(ip.stem), "city": city, "partition": part, "reference_kind": "none (Label Refiner output)"}
    if not allow_val and any(t["partition"] == "cowc_detector_dev_val" for t in tiles.values()):
        raise PermissionError("Vaihingen (val city) tiles found: pass allow_val=True / --allow-val (read-only demo) to open them")
    manifest = {"lr_output_dir": str(root), "gsd_cm": gsd_cm, "ds_key": ds_key, "loaded": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "tiles": len(tiles), "objects": sum(len(t["points"]) for t in tiles.values()), "skipped": skipped,
                "has_refinement_report": rp.exists(),
                "partitions": {p: sum(1 for t in tiles.values() if t["partition"] == p) for p in sorted({t["partition"] for t in tiles.values()})},
                "source_images": sorted({t["source_image"] for t in tiles.values()})}
    return tiles, manifest
