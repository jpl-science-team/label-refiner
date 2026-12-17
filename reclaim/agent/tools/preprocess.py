"""Preprocessing tools. They produce TEMPORARY annotation-generation views only (never saved as training
imagery, nothing generative). Every view keeps the original pixel grid, except crop_upscale, which returns
an explicit affine mapping so boxes are mapped back to original coordinates exactly."""
import cv2
import numpy as np

def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

def _to_bgr(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if g.ndim == 2 else g

def original(img, **_):
    return img.copy()

def clahe(img, clip=2.0, tiles=8, **_):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def percentile_norm(img, lo=1.0, hi=99.0, **_):
    f = img.astype(np.float32)
    a, b = np.percentile(f, lo), np.percentile(f, hi)
    return np.clip((f - a) / max(b - a, 1e-3) * 255, 0, 255).astype(np.uint8)

def adaptive_contrast(img, **_):
    """Global histogram equalization of luminance (adaptive to the tile histogram)."""
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)

def gamma_correction(img, gamma=None, **_):
    """gamma=None picks gamma so the median luminance maps to mid-gray (darkens high-key/saturated tiles)."""
    g = _gray(img).astype(np.float32) / 255.0
    if gamma is None:
        m = float(np.clip(np.median(g), 0.02, 0.98))
        gamma = float(np.clip(np.log(0.5) / np.log(m), 0.3, 3.0))
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)

def local_contrast_norm(img, sigma=8.0, **_):
    f = _gray(img).astype(np.float32)
    mu = cv2.GaussianBlur(f, (0, 0), sigma)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur((f - mu) ** 2, (0, 0), sigma), 1e-3))
    z = (f - mu) / sd
    return _to_bgr(np.clip(z * 40 + 128, 0, 255).astype(np.uint8))

def denoise_bilateral(img, d=5, sc=40, ss=5, **_):
    return cv2.bilateralFilter(img, d, sc, ss)

def edge_preserving(img, **_):
    return cv2.edgePreservingFilter(img, flags=cv2.RECURS_FILTER, sigma_s=20, sigma_r=0.3)

def gray_to_rgb_variants(img, variant="stretch3", **_):
    """For grayscale imagery: replicate a contrast-stretched luminance into 3 channels with different
    stretches so SAM's RGB encoder sees more separable intensities (no colour is invented)."""
    g = _gray(img)
    a = percentile_norm(g)
    b = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    c = cv2.equalizeHist(g)
    return np.dstack([a, b, c]) if variant == "stretch3" else _to_bgr(a)

VIEWS = {"original": original, "clahe": clahe, "percentile_norm": percentile_norm,
         "adaptive_contrast": adaptive_contrast, "gamma_correction": gamma_correction,
         "local_contrast_norm": local_contrast_norm, "denoise_bilateral": denoise_bilateral,
         "edge_preserving": edge_preserving, "gray_to_rgb_variants": gray_to_rgb_variants}

def make_view(img, name, **kw):
    out = VIEWS[name](img, **kw)
    assert out.shape[:2] == img.shape[:2], "views must keep the original pixel grid"
    return _to_bgr(out)

def crop_upscale(img, cx, cy, half, scale):
    """Crop a (2*half)^2 window around (cx,cy), upscale by 'scale'. Returns (view, to_view, to_orig)
    where to_view/to_orig map (x, y) between original and view coordinates."""
    h, w = img.shape[:2]
    x0, y0 = int(max(0, round(cx - half))), int(max(0, round(cy - half)))
    x1, y1 = int(min(w, round(cx + half))), int(min(h, round(cy + half)))
    crop = img[y0:y1, x0:x1]
    view = cv2.resize(crop, ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_CUBIC)
    # pixel-centre convention: original x maps to (x - x0 + 0.5) * scale - 0.5
    to_view = lambda x, y: ((x - x0 + 0.5) * scale - 0.5, (y - y0 + 0.5) * scale - 0.5)
    to_orig = lambda u, v: ((u + 0.5) / scale - 0.5 + x0, (v + 0.5) / scale - 0.5 + y0)
    return view, to_view, to_orig

def obb_to_orig(obb_view, to_orig, scale):
    cx, cy = to_orig(obb_view[0], obb_view[1])
    return [cx, cy, obb_view[2] / scale, obb_view[3] / scale, obb_view[4]]
