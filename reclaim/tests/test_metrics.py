import math
from evaluation.metrics import poly_iou, axial_angle_err_deg, match, image_metrics, image_recovered, paired_summary

def test_identical_and_disjoint():
    a = [10, 10, 8, 4, 0.3]
    assert abs(poly_iou(a, a) - 1) < 1e-9
    assert poly_iou(a, [100, 100, 8, 4, 0]) == 0.0

def test_rotated_square_known_value():
    # unit square vs same square rotated 45 deg: intersection = regular octagon area 2*(sqrt2-1)
    iou = poly_iou([0, 0, 1, 1, 0], [0, 0, 1, 1, math.pi / 4])
    inter = 2 * (math.sqrt(2) - 1)
    assert abs(iou - inter / (2 - inter)) < 1e-6

def test_axial_angle():
    assert abs(axial_angle_err_deg(0, math.pi) ) < 1e-9
    assert abs(axial_angle_err_deg(0.0, math.radians(100)) - 80) < 1e-6

def test_matching_and_image_metrics():
    refs = [[10, 10, 8, 4, 0], [40, 40, 8, 4, 0]]
    preds = [[10, 10, 8, 4, 0], [10.5, 10, 8, 4, 0], [80, 80, 8, 4, 0]]
    m = image_metrics(preds, refs)
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 2 and m["duplicates"] == 1

def test_recovery_requires_every_object():
    refs = [[10, 10, 8, 4, 0], [40, 40, 8, 4, 0]]
    assert image_recovered([refs[0], refs[1]], refs)
    assert not image_recovered([refs[0], None], refs)          # silently dropped object
    assert not image_recovered([refs[0], refs[1]], refs, [False, True])  # unresolved flag
    s = paired_summary([refs[0], None], refs, 0.25)
    assert s["missing_rate"] == 0.5 and s["mean_iou"] == 0.5
