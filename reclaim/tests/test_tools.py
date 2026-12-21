import math
import cv2, numpy as np
from agent.tools import preprocess as P, geometry as G
from agent.tools.library import Context, run_action
from evaluation.metrics import poly_iou, obb_corners

def synth(obb=(64, 64, 24, 10, 0.5), shape=(128, 128), shadow=False):
    img = np.full(shape + (3,), 90, np.uint8)
    if shadow:
        sh = [obb[0] + 5 * -math.sin(obb[4]), obb[1] + 5 * math.cos(obb[4]), obb[2], obb[3], obb[4]]
        cv2.fillPoly(img, [np.round(obb_corners(sh)).astype(np.int32)], (25, 25, 25))
    cv2.fillPoly(img, [np.round(obb_corners(obb)).astype(np.int32)], (200, 60, 60))
    return img

def test_views_keep_grid():
    img = synth()
    for v in P.VIEWS:
        assert P.make_view(img, v).shape == img.shape

def test_crop_upscale_roundtrip():
    img = synth()
    view, to_view, to_orig = P.crop_upscale(img, 64, 64, 20, 3)
    for x, y in [(50.0, 60.0), (70.25, 55.5)]:
        u, v = to_view(x, y); xb, yb = to_orig(u, v)
        assert abs(xb - x) < 1e-9 and abs(yb - y) < 1e-9
    ob = P.obb_to_orig([*to_view(64, 64), 30, 12, 0.2], to_orig, 3)
    assert abs(ob[0] - 64) < 1e-9 and abs(ob[2] - 10) < 1e-9

def test_fitters_recover_geometry():
    gt = [64, 64, 24, 10, 0.5]
    m = G.obb_mask(gt, (128, 128))
    for f in (G.fit_minarearect(m), G.fit_pca(m), G.fit_symmetric(m, (64, 64))):
        assert poly_iou(f, gt) > 0.8

def test_shadow_exclusion_removes_dark_band():
    gt = [64, 64, 24, 10, 0.5]
    img = synth(gt, shadow=True)
    sh = [gt[0] + 5 * -math.sin(gt[4]), gt[1] + 5 * math.cos(gt[4]), gt[2], gt[3], gt[4]]
    leak = G.obb_mask(gt, img.shape) | G.obb_mask(sh, img.shape)
    before = poly_iou(G.fit_minarearect(leak), gt)
    after = poly_iou(G.fit_minarearect(G.shadow_exclusion(leak, img, (64, 64))), gt)
    assert after > before + 0.1

def test_size_clamp_and_plausibility():
    ob = G.clamp_size([10, 10, 60, 30, 0], 0.25)   # 15 x 7.5 m -> clamped
    p = G.plausibility(ob, 0.25)
    assert p["L_m"] <= 6.5 + 1e-9 and p["W_m"] <= 2.6 + 1e-9

def test_classical_actions_run_without_sam():
    img = synth()
    ctx = Context("t", img, (64, 64), [64, 64, 40, 20, 0.5], 0.25, 18, [[30, 30, 18, 7, 0]] * 3, None)
    for a in ("keep_original", "size_prior_clamp", "contour_local@clahe"):
        c = run_action(a, ctx)
        assert len(c.obb) == 5 and c.compute_cost < 0.1
