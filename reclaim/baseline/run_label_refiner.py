#!/usr/bin/env python3
"""Run the ORIGINAL, UNCHANGED Label Refiner (scripts/refine_labels.py) on authorized dev tiles.

The Label Refiner source is executed in place from its read-only snapshot as a subprocess; RECLAIM
never edits it. This script only (1) writes point-label input folders in the format refine_labels.py
expects (YOLO "cls cx cy w h", normalized; w/h = the placeholder box size), (2) runs the script with
the documented CLI per dataset, and (3) records hashes, runtime and outputs in an immutable baseline
manifest. Sealed data (COWC Potsdam/Columbus test, EAGLE final_test) is never touched.
"""
import hashlib, json, os, subprocess, sys, time, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reclaim_io import load_pool_tiles, sha256_file

CFG = json.loads((ROOT / "configs/reclaim_config.json").read_text())
LR = (ROOT / CFG["label_refiner"]["path"]).resolve()
SCRIPT = LR / CFG["label_refiner"]["script"]
SAM = ROOT / CFG["sam_checkpoint"]["path"]
OUT = ROOT / "datasets/baseline"

def write_inputs(group, tiles, placeholder_px):
    d = OUT / "inputs" / group
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True); (d / "labels").mkdir(parents=True)
    pw, ph = placeholder_px
    for t in tiles:
        stem = t["tile_id"]
        os.symlink(t["img"], d / "images" / (stem + ".png"))
        lines = [f"0 {x / t['size']:.6f} {y / t['size']:.6f} {pw / t['size']:.6f} {ph / t['size']:.6f}"
                 for (x, y) in t["points"]]
        (d / "labels" / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    return d

def main():
    assert sha256_file(SAM) == CFG["sam_checkpoint"]["sha256_expected"], "SAM checkpoint hash mismatch"
    groups = []
    for g in ["eagle25", "cowc15", "cowc30", "cowc60"]:
        tiles = [t for t in load_pool_tiles() if t["ds"] == g]
        if g == "eagle25":
            ph = CFG["label_refiner_cli"]["eagle25_placeholder_px"]
        else:
            s = CFG["label_refiner_cli"]["cowc_placeholder_px_at_15cm"] * 15 / int(g[4:])
            ph = [s, s]
        groups.append((g, tiles, ph, CFG["label_refiner_cli"][g]))
    runs = []
    for g, tiles, ph, cli in groups:
        inp = write_inputs(g, tiles, ph)
        out = OUT / "label_refiner_outputs" / g
        if out.exists():
            shutil.rmtree(out)
        cmd = [sys.executable, str(SCRIPT), "--input", str(inp), "--output", str(out), "--model", str(SAM)] + cli
        t0 = time.time()
        p = subprocess.run(cmd, cwd=str(LR), capture_output=True, text=True)
        dt = time.time() - t0
        (OUT / "logs").mkdir(exist_ok=True)
        (OUT / "logs" / f"{g}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
        print(g, "rc", p.returncode, f"{dt:.1f}s", flush=True)
        runs.append({"group": g, "n_tiles": len(tiles), "n_points": sum(len(t["points"]) for t in tiles),
                     "cmd": cmd, "cwd": str(LR), "returncode": p.returncode, "runtime_s": round(dt, 2),
                     "placeholder_px": ph, "output": str(out)})
    man = {
        "generated_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "label_refiner_script": str(SCRIPT),
        "label_refiner_script_sha256": sha256_file(SCRIPT),
        "label_refiner_script_git_blob": subprocess.run(["git", "hash-object", str(SCRIPT)], capture_output=True, text=True).stdout.strip(),
        "sam_checkpoint_sha256": sha256_file(SAM),
        "python": sys.version, "device": "cpu",
        "runs": runs,
        "immutability": "Outputs in datasets/baseline/label_refiner_outputs are written once and chmod a-w; RECLAIM repairs are written elsewhere.",
    }
    (OUT / "baseline_manifest.json").write_text(json.dumps(man, indent=1))
    subprocess.run(["chmod", "-R", "a-w", str(OUT / "label_refiner_outputs")])

if __name__ == "__main__":
    main()
