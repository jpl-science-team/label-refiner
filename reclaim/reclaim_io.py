"""Dataset access layer for RECLAIM: authorized dev tiles only, with pool assignment from the frozen manifest.

All tile geometry is in ORIGINAL tile pixel coordinates. OBB = (cx, cy, L, W, theta) with L >= W and
theta = direction of the long side in radians, canonicalized to [-pi/2, pi/2).
"""
import hashlib, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parent
TILES_JSON = Path("/workspace/ijcnn2027-inverse-geom/results/tiles.json")
SEALED_MARKERS = ("Potsdam", "Columbus", "final_test")

def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def canon(obb):
    cx, cy, a, b, th = map(float, obb)
    if b > a:
        a, b, th = b, a, th + math.pi / 2
    th = (th + math.pi / 2) % math.pi - math.pi / 2
    return [cx, cy, a, b, th]

def tile_id(t):
    name = t["tile"].replace("|", "__").replace(".jpg", "").replace(".JPG", "").replace(".png", "")
    return f"{t['ds']}__{name}"

def source_image(t):
    """Source image (EAGLE photo) or source mosaic (COWC scene) a tile was cut from."""
    if t["ds"].startswith("eagle"):
        return t["tile"].split("|")[0]
    # COWC dev tiles are all cut from ONE Vaihingen ISPRS mosaic, rendered at 15/30/60 cm
    city = t["tile"].split("__", 1)[1].split("_TOP_")[0]
    return "COWC_" + city

def load_pool_tiles(include=("eagle25", "cowc15", "cowc30", "cowc60")):
    tiles = json.loads(TILES_JSON.read_text())
    out = []
    for t in tiles:
        if t["ds"] not in include:
            continue
        assert not any(m in t["img"] for m in SEALED_MARKERS), f"sealed path {t['img']}"
        r = dict(t)
        r["tile_id"] = tile_id(t)
        r["source_image"] = source_image(t)
        r["gt"] = [canon(g) for g in t["gt"]]
        if t["ds"].startswith("eagle"):
            # EAGLE point annotations = centres of the human OBBs (as in the refiner benchmark prompts)
            r["points"] = [[g[0], g[1]] for g in r["gt"]]
            r["reference_kind"] = "human_obb"
        else:
            r["points"] = [list(p) for p in t["points"]]
            r["reference_kind"] = "pseudo_obb_not_human"
        out.append(r)
    return out

def load_manifest(name="pools_v1.json"):
    return json.loads((ROOT / "manifests" / name).read_text())

def pool_of(tile, manifest=None):
    m = manifest or load_manifest()
    for pool, spec in m["pools"].items():
        if tile["source_image"] in spec.get("source_images", []) and tile["ds"] in spec.get("datasets", []):
            return pool
    return None
