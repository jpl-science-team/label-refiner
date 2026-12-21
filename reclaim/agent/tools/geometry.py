"""Geometric refinement tools: mask -> OBB fitting variants, mask cleanup, shadow exclusion, centre
consistency, width/length/orientation correction and GSD-scaled physical plausibility."""
import math
import cv2
import numpy as np
from reclaim_io import canon

CAR_L_M, CAR_W_M = (3.0, 6.5), (1.3, 2.6)
TYPICAL_M = (4.5, 1.85)

def largest_component(mask, seed=None):
    m = mask.astype(np.uint8)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    if seed is not None:
        x, y = int(round(seed[0])), int(round(seed[1]))
        if 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and lab[y, x] > 0:
            return lab == lab[y, x]
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return lab == int(np.argmax(sizes))

# v2 audit (experiments/v2/audit_color_coords.py, pixel-centre-sampled human OBBs): minAreaRect over contour
# pixel centres under-measures L/W by ~0.39/0.26 px (identical to the Label Refiner's mask_to_yolo_obb), while
# v1 fit_pca/fit_symmetric added +1 px and OVER-measured by ~0.68/0.81 px. v2 uses the same pixel-centre extent
# convention in every fitter (LEGACY_PCA_PLUS_ONE=False). experiments/build_candidates.py (v1) pins it to True.
LEGACY_PCA_PLUS_ONE = False

def fit_minarearect(mask, pixel_edge=False):
    """pixel_edge=True adds +1 px to L and W (audit option only; the audit shows it over-corrects)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    if w < 1 or h < 1:
        return None
    if pixel_edge:
        w, h = w + 1.0, h + 1.0
    return canon([cx, cy, w, h, math.radians(ang)])

def fit_pca(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return None
    P = np.stack([xs, ys], 1).astype(np.float64)
    mu = P.mean(0); C = np.cov((P - mu).T)
    ev, V = np.linalg.eigh(C)
    u = V[:, 1]; v = V[:, 0]
    a = (P - mu) @ u; b = (P - mu) @ v
    e = 1.0 if LEGACY_PCA_PLUS_ONE else 0.0
    L = a.max() - a.min() + e; W = b.max() - b.min() + e
    c = mu + u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
    return canon([c[0], c[1], L, W, math.atan2(u[1], u[0])])

def fit_symmetric(mask, point):
    """Symmetry-constrained fit: PCA axis, box centred on the label point, extents = 2*max |offset|
    along each axis using the 95th percentile (robust to leakage tails)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return None
    P = np.stack([xs, ys], 1).astype(np.float64)
    ob = fit_pca(mask)
    th = ob[4]; u = np.array([math.cos(th), math.sin(th)]); v = np.array([-u[1], u[0]])
    d = P - np.array(point, float)
    e = 1.0 if LEGACY_PCA_PLUS_ONE else 0.0
    L = 2 * np.percentile(np.abs(d @ u), 95) + e; W = 2 * np.percentile(np.abs(d @ v), 95) + e
    return canon([point[0], point[1], L, W, th])

def morph_cleanup(mask, r=1):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m.astype(bool)

def shadow_exclusion(mask, img, point, k=1.0):
    """Remove mask pixels that are markedly darker than the mask's own median luminance AND low in
    chroma (shadow evidence = intensity drop without a hue change), then keep the component at the point."""
    if mask.sum() < 10:
        return mask
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    Lc = lab[..., 0]; chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    vals = Lc[mask]
    med, sd = np.median(vals), vals.std() + 1e-3
    shadow = mask & (Lc < med - k * sd) & (chroma < np.median(chroma[mask]) + 5)
    keep = mask & ~shadow
    if keep.sum() < 0.3 * mask.sum():
        return mask
    return largest_component(morph_cleanup(keep, 1), point)

def recenter(obb, point):
    return canon([point[0], point[1], obb[2], obb[3], obb[4]])

def plausibility(obb, gsd_m):
    L, W = obb[2] * gsd_m, obb[3] * gsd_m
    return {"L_m": L, "W_m": W, "aspect": obb[2] / max(obb[3], 1e-6),
            "plausible": CAR_L_M[0] <= L <= CAR_L_M[1] and CAR_W_M[0] <= W <= CAR_W_M[1] and obb[2] / max(obb[3], 1e-6) >= 1.3}

def clamp_size(obb, gsd_m, ref_size_px=None):
    """Width/length correction: clamp L and W into the GSD-scaled physical car range; if a reference
    size (e.g. median of plausible neighbours) is given, clamp toward it. Keeps centre and angle."""
    L, W = obb[2], obb[3]
    lo_L, hi_L = CAR_L_M[0] / gsd_m, CAR_L_M[1] / gsd_m
    lo_W, hi_W = CAR_W_M[0] / gsd_m, CAR_W_M[1] / gsd_m
    if ref_size_px is not None:
        L = float(np.clip(L, 0.85 * ref_size_px[0], 1.15 * ref_size_px[0]))
        W = float(np.clip(W, 0.85 * ref_size_px[1], 1.15 * ref_size_px[1]))
    return canon([obb[0], obb[1], float(np.clip(L, lo_L, hi_L)), float(np.clip(W, lo_W, hi_W)), obb[4]])

def obb_mask(obb, shape):
    from evaluation.metrics import obb_corners
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(obb_corners(obb)).astype(np.int32)], 1)
    return m.astype(bool)
