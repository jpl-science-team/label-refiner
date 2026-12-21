"""RECLAIM v2: candidate-specific annotation diagnostics d(x, a) for every generated repair candidate.

Unlike the 17 object descriptors (computed once per object from the ORIGINAL box), every feature here is computed
for the candidate OBB itself, so candidates of the same object can be told apart:
  mask stability, segmentation agreement, boundary alignment, neighbouring-object overlap, centre consistency,
  geometric plausibility (+ movement relative to the original box).
Definitions are fixed in experiments/v2/prereg_reclaim_v2.json. Compute: one SAM decoder call per distinct
candidate OBB on an already-encoded tile (0.05 units each); everything else is classical.
"""
import math
import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
from evaluation.metrics import poly_iou, obb_corners
from agent.tools import geometry as G

DIAG_NAMES = ["sam_stability", "sam_pred_iou", "seg_iou", "seg_fill", "seg_outside",
              "boundary_ratio", "boundary_normal_align", "nb_max_iou", "nb_covered_frac", "nb_points_inside",
              "center_to_point", "center_to_mask", "L_m", "W_m", "aspect", "implausibility", "in_range",
              "iou_to_original", "log_area_ratio", "ok"]
TYPICAL_L_M, TYPICAL_W_M, SD_L_M, SD_W_M = 4.5, 1.85, 0.8, 0.25

def center_sampled_mask(obb, shape):
    """Pixel (x, y) is ON iff its centre lies inside the OBB polygon (pixel-centre convention, see v2 audit)."""
    H, W = shape[:2]
    P = Polygon(obb_corners(obb))
    m = np.zeros((H, W), bool)
    x0, y0 = max(0, int(math.floor(P.bounds[0]))), max(0, int(math.floor(P.bounds[1])))
    x1, y1 = min(W - 1, int(math.ceil(P.bounds[2]))), min(H - 1, int(math.ceil(P.bounds[3])))
    if x1 < x0 or y1 < y0:
        return m
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    m[y0:y1 + 1, x0:x1 + 1] = shapely.contains_xy(P, xx.ravel().astype(float), yy.ravel().astype(float)).reshape(xx.shape)
    return m

class TileGradients:
    def __init__(self, img_bgr):
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        self.gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        self.gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        self.mag = np.hypot(self.gx, self.gy)
        self.H, self.W = g.shape

    def window_mean(self, cx, cy, half):
        x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
        x1, y1 = min(self.W, int(cx + half) + 1), min(self.H, int(cy + half) + 1)
        w = self.mag[y0:y1, x0:x1]
        return float(w.mean()) if w.size else 0.0

    def perimeter(self, obb):
        C = obb_corners(obb)
        mags, aligns = [], []
        for k in range(4):
            p, q = C[k], C[(k + 1) % 4]
            e = q - p; ln = float(np.hypot(*e))
            if ln < 1e-6:
                continue
            n = np.array([-e[1], e[0]]) / ln
            for t in np.linspace(0, 1, max(4, int(math.ceil(ln))) + 1)[:-1]:
                x, y = p + t * e
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < self.W and 0 <= yi < self.H:
                    gx, gy = self.gx[yi, xi], self.gy[yi, xi]; m = float(self.mag[yi, xi])
                    mags.append(m); aligns.append(abs(gx * n[0] + gy * n[1]))
        if not mags:
            return 0.0, 0.0
        mags = np.array(mags); aligns = np.array(aligns)
        return float(mags.mean()), float(aligns.sum() / (mags.sum() + 1e-9))

def sam_box_mask(predictor, obb, shape):
    """SAM decode for this candidate: its axis-aligned bbox + a positive point at its centre (RGB embedding must
    already be set). Returns (component mask at the centre, stability, predicted IoU)."""
    H, W = shape[:2]
    C = obb_corners(obb)
    box = np.array([[np.clip(C[:, 0].min(), 0, W - 1), np.clip(C[:, 1].min(), 0, H - 1),
                     np.clip(C[:, 0].max(), 0, W - 1), np.clip(C[:, 1].max(), 0, H - 1)]], float)
    cx, cy = float(np.clip(obb[0], 0, W - 1)), float(np.clip(obb[1], 0, H - 1))
    logits, iou_pred, _ = predictor.predict(point_coords=np.array([[cx, cy]]), point_labels=np.array([1]), box=box,
                                            multimask_output=False, return_logits=True)
    lg = logits[0]
    hi, lo = (lg > 1.0).sum(), (lg > -1.0).sum()
    stab = float(hi / lo) if lo > 0 else 0.0
    m = lg > 0
    if m.any():
        m = G.largest_component(m, (cx, cy))
    return m, stab, float(iou_pred[0])

def candidate_diagnostics(cand_obb, ok, original_obb, point, neighbor_obbs, neighbor_points, gsd_m, car_len_px,
                          grads, shape, predictor=None, sam_cache=None):
    key = tuple(round(float(v), 3) for v in cand_obb)
    if predictor is not None:
        if sam_cache is not None and key in sam_cache:
            m, stab, piou = sam_cache[key]
        else:
            m, stab, piou = sam_box_mask(predictor, cand_obb, shape)
            if sam_cache is not None:
                sam_cache[key] = (m, stab, piou)
    else:
        m, stab, piou = np.zeros(shape[:2], bool), 0.0, 0.0
    pm = center_sampled_mask(cand_obb, shape)
    inter = float((m & pm).sum()); uni = float((m | pm).sum())
    seg_iou = inter / uni if uni > 0 else 0.0
    seg_fill = inter / pm.sum() if pm.sum() > 0 else 0.0
    seg_out = float((m & ~pm).sum()) / m.sum() if m.sum() > 0 else 1.0
    pmag, palign = grads.perimeter(cand_obb)
    wmean = grads.window_mean(point[0], point[1], car_len_px)
    P = Polygon(obb_corners(cand_obb))
    near = [o for o in neighbor_obbs if math.hypot(o[0] - cand_obb[0], o[1] - cand_obb[1]) < 3 * car_len_px]
    nb_max = max([poly_iou(cand_obb, o) for o in near], default=0.0)
    cov = 0.0
    if near and P.area > 0:
        U = unary_union([Polygon(obb_corners(o)) for o in near])
        cov = float(P.intersection(U).area / P.area)
    pts_in = 0
    if neighbor_points:
        npts = np.array(neighbor_points, float)
        pts_in = int(shapely.contains_xy(P, npts[:, 0], npts[:, 1]).sum())
    c2p = math.hypot(cand_obb[0] - point[0], cand_obb[1] - point[1]) / car_len_px
    if m.any():
        ys, xs = np.nonzero(m); c2m = math.hypot(cand_obb[0] - xs.mean(), cand_obb[1] - ys.mean()) / max(cand_obb[2], 1.0)
    else:
        c2m = 1.0
    L_m, W_m = cand_obb[2] * gsd_m, cand_obb[3] * gsd_m
    pl = G.plausibility(cand_obb, gsd_m)
    impl = ((L_m - TYPICAL_L_M) / SD_L_M) ** 2 + ((W_m - TYPICAL_W_M) / SD_W_M) ** 2
    area_c = cand_obb[2] * cand_obb[3]; area_o = max(original_obb[2] * original_obb[3], 1e-6)
    d = {"sam_stability": stab, "sam_pred_iou": piou, "seg_iou": seg_iou, "seg_fill": seg_fill, "seg_outside": seg_out,
         "boundary_ratio": pmag / (wmean + 1e-6), "boundary_normal_align": palign, "nb_max_iou": nb_max, "nb_covered_frac": cov,
         "nb_points_inside": float(pts_in), "center_to_point": c2p, "center_to_mask": c2m, "L_m": L_m, "W_m": W_m,
         "aspect": cand_obb[2] / max(cand_obb[3], 1e-6), "implausibility": impl, "in_range": float(pl["plausible"]),
         "iou_to_original": poly_iou(cand_obb, original_obb), "log_area_ratio": math.log(max(area_c, 1e-6) / area_o), "ok": float(bool(ok))}
    return d, m

def stateless_diagnostic_scores(diags):
    """Pre-registered training-free selection: z within the object's K candidates.
    score = z(stability) + z(seg_iou) + z(boundary_ratio) - z(nb_max_iou) - z(center_to_point) - z(implausibility)."""
    keys = list(diags)
    def z(name):
        v = np.array([diags[k][name] for k in keys], float); s = v.std()
        return (v - v.mean()) / s if s > 1e-9 else np.zeros_like(v)
    sc = z("sam_stability") + z("seg_iou") + z("boundary_ratio") - z("nb_max_iou") - z("center_to_point") - z("implausibility")
    return dict(zip(keys, sc.tolist()))
