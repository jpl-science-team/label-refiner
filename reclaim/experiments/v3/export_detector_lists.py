#!/usr/bin/env python3
"""Partition-safe detector dataset export (writes image LISTS only - no training is launched; detector training is
NOT authorized in v3 / v3.1).

Every downstream detector training / validation export must go through this module so that it consumes the ONE
canonical partition manifest (partitions.py):
  * COWC training images  : only cowc_dev_feedback mosaics (Toronto 03553 / 03559, Selwyn RIGHT 0001 / 0003);
  * COWC validation images: only cowc_detector_dev_val (Vaihingen);
  * annotation-evaluation mosaics (Toronto 03747, Selwyn LEFT 0004, all Utah), sealed final evaluation (Potsdam,
    Columbus, reserved EAGLE final test) and EAGLE images pending approval are refused (fail closed);
  * pilot tiles are excluded from formal analysis and therefore from every formal export;
  * quarantined feedback records never contribute labels.
Degraded / resampled derivatives inherit the partition of their source mosaic (resolved from the file name).
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import partitions as PART


def build_lists(train_items, val_items, condition, exclude_pilot=True):
    """train_items / val_items: iterables of image identifiers or paths. Returns the export dict or raises."""
    canon = PART.load_canonical()
    pilot = set(canon.bucket("pilot_usability")["tiles"]) if exclude_pilot else set()
    train, val, dropped_pilot = [], [], []
    for it in train_items:
        canon.assert_detector_training(it)
        if any(n in str(it) for n in pilot):
            dropped_pilot.append(str(it)); continue
        train.append(str(it))
    for it in val_items:
        canon.assert_detector_validation(it)
        val.append(str(it))
    if set(train) & set(val):
        raise PART.PartitionViolation("an image appears in both detector training and validation lists")
    return {"condition": condition, "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "canonical_sha256": canon.sha256,
            "canonical_version": canon.version, "train": sorted(train), "val": sorted(val), "excluded_pilot_tiles": sorted(dropped_pilot),
            "train_partitions": sorted({canon.partition_of(t) for t in train}), "val_partitions": sorted({canon.partition_of(v) for v in val})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, help="e.g. cowc_original_lr / cowc_static / cowc_reclaim")
    ap.add_argument("--train-list", required=True, help="text file: one image path per line")
    ap.add_argument("--val-list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = lambda p: [l.strip() for l in Path(p).read_text().splitlines() if l.strip()]
    ex = build_lists(rd(a.train_list), rd(a.val_list), a.condition)
    Path(a.out).write_text(json.dumps(ex, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in ex.items()}))


if __name__ == "__main__":
    main()
