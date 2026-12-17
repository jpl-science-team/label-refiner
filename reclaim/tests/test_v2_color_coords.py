"""v2 Step 2: SAM colour-format handling and coordinate-transform round trips."""
import math, re
from pathlib import Path
import cv2, numpy as np, pytest
from shapely.geometry import Polygon
from reclaim_io import canon
from evaluation.metrics import poly_iou, obb_corners
from agent.tools.segmentation import to_sam_input, SamBackend, yolo8_to_obb, import_label_refiner
from agent.tools import geometry as G, preprocess as P
from agent.diagnosis.candidate_diagnostics import center_sampled_mask

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)

def bgr():
    a = np.zeros((4, 4, 3), np.uint8); a[..., 0] = 10; a[..., 1] = 20; a[..., 2] = 30   # B=10 G=20 R=30
    return a

def test_to_sam_input_rgb_and_legacy():
    out = to_sam_input(bgr(), "rgb")
    assert tuple(out[0, 0]) == (30, 20, 10)            # RGB order, as SamPredictor.set_image(image_format="RGB") expects
    assert tuple(to_sam_input(bgr(), "bgr_legacy")[0, 0]) == (10, 20, 30)

def test_sam_backend_hands_rgb_to_set_image():
    seen = []
    class FakePred:
        features = original_size = input_size = None
        def set_image(self, img):
            seen.append(img.copy())
    for mode, first in (("rgb", 30), ("bgr_legacy", 10)):
        sb = SamBackend.__new__(SamBackend)
        sb.color, sb.predictor, sb._key, sb._cache, sb.encoder_calls = mode, FakePred(), None, {}, 0
        sb.set(("t", mode), bgr())
        assert seen[-1][0, 0, 0] == first
    with pytest.raises(AssertionError):
        SamBackend.__new__(SamBackend).__init__(color="bgr")

def test_original_label_refiner_quirk_is_documented():
    """The UNCHANGED refine_labels.py reads with cv2.imread (BGR) and passes it straight to set_image."""
    src = (ROOT.parent / "scripts/refine_labels.py").read_text()
    assert "img = cv2.imread(str(img_path))" in src and "predictor.set_image(img)" in src
    assert "image_format" not in src

def rand_obb():
    return canon([RNG.uniform(50, 450), RNG.uniform(50, 450), RNG.uniform(8, 40), RNG.uniform(3, 15), RNG.uniform(-math.pi, math.pi)])

def test_canon_idempotent_and_angle_equivalence():
    for _ in range(200):
        o = rand_obb()
        assert np.allclose(canon(o), o)
        assert -math.pi / 2 <= o[4] < math.pi / 2 and o[2] >= o[3]
        alt = [o[0], o[1], o[3], o[2], o[4] + math.pi / 2 + math.pi]     # swapped sides, rotated by 3pi/2
        assert poly_iou(canon(alt), o) == pytest.approx(1.0, abs=1e-9)

def test_corners_yolo8_roundtrip_and_winding():
    for _ in range(200):
        o = rand_obb(); C = obb_corners(o)
        v = (C / np.array([512, 512])).ravel().tolist()
        back = yolo8_to_obb(v, 512, 512)
        assert poly_iou(back, o) > 0.999
        assert Polygon(C).is_valid and Polygon(C[::-1]).area == pytest.approx(Polygon(C).area)

def test_iou_symmetric_self_and_known_value():
    a = [100, 100, 20, 10, 0.3]; b = [103, 101, 18, 9, 0.5]
    assert poly_iou(a, b) == pytest.approx(poly_iou(b, a))
    assert poly_iou(a, a) == pytest.approx(1.0)
    assert poly_iou([0, 0, 2, 2, 0], [1, 0, 2, 2, 0]) == pytest.approx(1 / 3)

def test_label_refiner_rect_to_obb_order_and_roundtrip():
    lr = import_label_refiner()
    for deg in np.arange(-90, 90, 2.5):
        rect = ((200.3, 180.7), (21.0, 8.5), float(deg))
        v = lr.rect_to_obb(rect, 512, 512)
        Pp = np.array(v).reshape(4, 2) * 512
        assert Polygon(Pp).is_valid and Polygon(Pp).area == pytest.approx(21 * 8.5, rel=1e-3)
        ob = yolo8_to_obb(v, 512, 512)
        assert ob[2] == pytest.approx(21.0, abs=1e-3) and ob[3] == pytest.approx(8.5, abs=1e-3)
        (cx, cy), (L, W), ang = lr.obb_rect(v, 512, 512)
        assert poly_iou(canon([cx, cy, L, W, math.radians(ang)]), ob) > 0.999

def test_crop_upscale_inverse():
    img = (RNG.random((128, 160, 3)) * 255).astype(np.uint8)
    view, to_v, to_o = P.crop_upscale(img, 70.4, 60.2, 20, 4)
    for x, y in [(55.0, 45.0), (70.4, 60.2), (89.9, 79.1)]:
        u, v = to_v(x, y); xx, yy = to_o(u, v)
        assert xx == pytest.approx(x) and yy == pytest.approx(y)
    ob = P.obb_to_orig([*to_v(70.4, 60.2), 80, 32, 0.4], to_o, 4)
    assert ob[:2] == pytest.approx([70.4, 60.2]) and ob[2] == pytest.approx(20) and ob[3] == pytest.approx(8)

def test_pixel_convention_fitters_consistent():
    """v2 fix: minAreaRect and PCA fitters use the same pixel-centre extent convention (no stray +1 px)."""
    dl = {"mar": [], "pca": []}
    for _ in range(60):
        o = canon([256.3, 250.6, RNG.uniform(14, 30), RNG.uniform(6, 12), RNG.uniform(-1.5, 1.5)])
        m = center_sampled_mask(o, (512, 512))
        a = G.fit_minarearect(m); b = G.fit_pca(m)
        dl["mar"].append(a[2] - o[2]); dl["pca"].append(b[2] - o[2])
        assert poly_iou(a, o) > 0.8
    assert abs(np.mean(dl["mar"])) < 0.6 and abs(np.mean(dl["pca"])) < 0.6
    G.LEGACY_PCA_PLUS_ONE = True
    try:
        m = center_sampled_mask([256.3, 256.3, 20, 8, 0.0], (512, 512))
        assert G.fit_pca(m)[2] == pytest.approx(20, abs=0.01)   # legacy +1 on a 20-pixel-wide axis-aligned box
    finally:
        G.LEGACY_PCA_PLUS_ONE = False
    assert G.fit_pca(center_sampled_mask([256.3, 256.3, 20, 8, 0.0], (512, 512)))[2] == pytest.approx(19, abs=0.01)

def test_sam_input_preserves_geometry():
    img = np.zeros((64, 80, 3), np.uint8)
    assert to_sam_input(img).shape == img.shape and P.make_view(img, "clahe").shape == img.shape
