"""Segmentation adapters.

* LabelRefinerAdapter imports the UNCHANGED scripts/refine_labels.py from the repo (main branch file) and
  calls its own sam_mask / two_pass_box / mask_to_yolo_obb with the dataset's documented settings.
  Module-level settings are set on the imported module object only (the file is never edited).
* local_contour_segment is a non-SAM point-seeded intensity/edge/contour segmentation.
"""
import importlib.util, json, math, time
from pathlib import Path
import cv2
import numpy as np
from reclaim_io import canon

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs/reclaim_config.json").read_text())

def import_label_refiner():
    path = (ROOT / CFG["label_refiner"]["path"] / CFG["label_refiner"]["script"]).resolve()
    spec = importlib.util.spec_from_file_location("label_refiner_refine_labels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def yolo8_to_obb(v, w, h):
    pts = np.array(v, np.float32).reshape(4, 2) * np.array([w, h], np.float32)
    (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
    return canon([cx, cy, a, b, math.radians(ang)])

def to_sam_input(img_bgr, color="rgb"):
    """Array handed to SamPredictor.set_image (default image_format='RGB').
    RECLAIM views are cv2/BGR arrays; 'rgb' converts them, 'bgr_legacy' passes them unchanged (v1 / Label Refiner)."""
    if color == "bgr_legacy" or img_bgr.ndim == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

class SamBackend:
    """One SAM ViT-B predictor with a per-(tile, view) embedding cache (CPU)."""
    COLOR_MODES = ("rgb", "bgr_legacy")

    def __init__(self, ckpt=None, device="cpu", color="rgb"):
        """color: 'rgb' (v2 default, correct) converts the cv2 BGR array to RGB before set_image, as
        SamPredictor.set_image(image_format='RGB') expects. 'bgr_legacy' reproduces the original Label
        Refiner / RECLAIM v1 behaviour (cv2.imread BGR array passed as-is -> R and B channels swapped)."""
        assert color in self.COLOR_MODES, color
        self.color = color
        from segment_anything import sam_model_registry, SamPredictor
        ckpt = ckpt or str(ROOT / CFG["sam_checkpoint"]["path"])
        sam = sam_model_registry["vit_b"](checkpoint=ckpt).to(device).eval()
        self.predictor = SamPredictor(sam)
        self._key = None
        self._cache = {}
        self.encoder_calls = 0

    def set(self, key, img):
        if self._key == key:
            return
        if key in self._cache:
            feats, orig, inp = self._cache[key]
            p = self.predictor
            p.features, p.original_size, p.input_size, p.is_image_set = feats, orig, inp, True
        else:
            self.predictor.set_image(to_sam_input(img, self.color))
            self.encoder_calls += 1
            p = self.predictor
            self._cache[key] = (p.features, p.original_size, p.input_size)
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        self._key = key

    def predict(self, points, labels, box=None, multimask=False):
        return self.predictor.predict(point_coords=np.asarray(points, float), point_labels=np.asarray(labels),
                                      box=None if box is None else np.asarray([box], float), multimask_output=multimask)

class LabelRefinerAdapter:
    """Calls the Label Refiner's own prompting + filtering functions (Option 0 code path)."""
    def __init__(self, sam: SamBackend, car_length_px, box_half_px=None, center_on_point=True):
        self.lr = import_label_refiner()
        self.sam = sam
        lr = self.lr
        lr.CAR_LENGTH = car_length_px
        if box_half_px is not None:
            lr.BOX_HALF_SIZE = box_half_px * lr.BASE_CAR_LENGTH / car_length_px
        lr.CENTER_ON_POINT = center_on_point
        lr.TWO_PASS = True

    def two_pass(self, x, y, w, h):
        v = self.lr.two_pass_box(self.sam.predictor, x, y, None, w, h)
        if v is None:
            return None
        if self.lr.CENTER_ON_POINT:
            v = self.lr.adjust_sam_box(v, x, y, w, h)
        return yolo8_to_obb(v, w, h)

    def point_mask(self, x, y):
        return self.lr.sam_mask(self.sam.predictor, x, y, None, None, None)

    def passes_filters(self, mask, w, h):
        return self.lr.mask_to_yolo_obb(mask, w, h) is not None

def local_contour_segment(img, point, car_len_px):
    """Point-seeded local Otsu segmentation on the luminance window; polarity chosen from the seed."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = int(max(6, round(1.0 * car_len_px)))
    x, y = int(round(point[0])), int(round(point[1]))
    H, W = g.shape
    x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(W, x + r + 1), min(H, y + r + 1)
    win = cv2.GaussianBlur(g[y0:y1, x0:x1], (3, 3), 0)
    t, fg = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    seed_v = win[min(y - y0, win.shape[0] - 1), min(x - x0, win.shape[1] - 1)]
    fg = fg > 0 if seed_v >= t else fg == 0
    n, lab = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    sy, sx = min(y - y0, win.shape[0] - 1), min(x - x0, win.shape[1] - 1)
    m = np.zeros_like(g, bool)
    if lab[sy, sx] > 0:
        m[y0:y1, x0:x1] = lab == lab[sy, sx]
    return m
