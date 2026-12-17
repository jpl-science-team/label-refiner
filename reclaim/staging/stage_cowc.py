#!/usr/bin/env python3
"""RECLAIM v2 COWC staging helper (primary workflow: Label Refiner output -> RECLAIM GUI, no needs_refinement step).

  # (a) optional: run the UNCHANGED Label Refiner on authorized COWC TRAINING tiles (images/ + YOLO point labels/)
  python staging/stage_cowc.py --run-label-refiner --input <COWC_Points_512/train> --out <lr_out_dir>
  # (b) validate any Label Refiner output directory and record a staging manifest (images are NOT copied)
  python staging/stage_cowc.py --lr-output-dir <lr_out_dir> --gsd-cm 15
  # (c) open it
  python gui/server.py --lr-output-dir <lr_out_dir> --gsd-cm 15

needs_refinement/<split> folders from the old manual workflow are optional; they have the same layout and can be passed
as --lr-output-dir too. Sealed scenes (Potsdam, Columbus, EAGLE final_test) are refused by staging/lr_output.py.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from staging.lr_output import load_lr_output_dir, assert_not_sealed

def run_label_refiner(inp, out, extra):
    cfg = json.loads((ROOT / "configs/reclaim_config.json").read_text())
    repo = (ROOT / cfg["label_refiner"]["path"]).resolve()
    script = repo / cfg["label_refiner"]["script"]
    assert_not_sealed(inp); assert_not_sealed(out)
    cmd = [sys.executable, str(script), "--input", str(Path(inp).resolve()), "--output", str(Path(out).resolve()),
           "--model", str(ROOT / cfg["sam_checkpoint"]["path"])] + list(extra)
    t0 = time.time(); p = subprocess.run(cmd, cwd=str(repo))
    return {"cmd": cmd, "returncode": p.returncode, "runtime_s": round(time.time() - t0, 1)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-label-refiner", action="store_true")
    ap.add_argument("--input"); ap.add_argument("--out")
    ap.add_argument("--lr-output-dir")
    ap.add_argument("--gsd-cm", type=float, default=15.0)
    ap.add_argument("--allow-val", action="store_true")
    ap.add_argument("--lr-args", nargs=argparse.REMAINDER, default=[], help="extra refine_labels.py CLI args (COWC defaults if empty)")
    a = ap.parse_args()
    run = None
    if a.run_label_refiner:
        run = run_label_refiner(a.input, a.out, a.lr_args)
        a.lr_output_dir = a.out
    tiles, man = load_lr_output_dir(a.lr_output_dir, gsd_cm=a.gsd_cm, allow_val=a.allow_val)
    man["label_refiner_run"] = run
    man["next"] = f"/workspace/miniforge3/envs/reclaim/bin/python gui/server.py --lr-output-dir {Path(a.lr_output_dir).resolve()} --gsd-cm {a.gsd_cm}"
    d = ROOT / "datasets/staged"; d.mkdir(parents=True, exist_ok=True)
    p = d / (Path(a.lr_output_dir).resolve().name + "_staged_manifest.json")
    p.write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("tiles", "objects", "partitions", "has_refinement_report", "next")}, indent=1))

if __name__ == "__main__":
    main()
