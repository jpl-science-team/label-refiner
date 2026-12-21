"""Explicit, interpretable diagnosis descriptors (image condition + candidate geometry) and a rule-based
suspected-failure category with a human-readable explanation.

Grayscale vs. intensity clipping are measured SEPARATELY:
  * is_grayscale / chroma_mean: absence of colour (e.g. COWC Vaihingen 'Gray' mosaics),
  * clip_hi_frac / clip_lo_frac: fraction of pixels at the sensor limits (>=250 or <=5), i.e. actual clipping,
  * high_key: median luminance >= 200 (bright/'washed-out' look without necessarily clipping).
"""
import math
import cv2
import numpy as np

FEATURE_NAMES = ["is_grayscale", "chroma_mean", "clip_hi_frac", "clip_lo_frac", "high_key", "local_contrast",
                 "dynamic_range", "shadow_ratio", "footprint_px", "neighbor_density", "bg_texture",
                 "cand_L_m", "cand_W_m", "cand_aspect", "cand_center_off", "cand_plausible", "src_fallback_or_corrected"]

def image_condition(img, point, car_len_px, neighbor_points=()):
    r = int(max(8, round(1.5 * car_len_px)))
    x, y = int(round(point[0])), int(round(point[1]))
    H, W = img.shape[:2]
    win = img[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)]
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * 100 / 255.0
    g = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    b, gch, rch = [win[..., i].astype(np.float32) for i in range(3)]
    chan_diff = float(np.mean(np.abs(b - gch) + np.abs(gch - rch)))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    p1, p10, p50, p99 = np.percentile(g, [1, 10, 50, 99])
    dark = g < min(p10, p50 - 25)
    nd = sum(1 for (px_, py_) in neighbor_points if 0 < math.hypot(px_ - point[0], py_ - point[1]) < 2.0 * car_len_px)
    return {"is_grayscale": float(chan_diff < 3.0), "chroma_mean": float(chroma.mean()),
            "clip_hi_frac": float((g >= 250).mean()), "clip_lo_frac": float((g <= 5).mean()),
            "high_key": float(p50 >= 200), "local_contrast": float(g.std() / 255.0),
            "dynamic_range": float((p99 - p1) / 255.0), "shadow_ratio": float(dark.mean()),
            "footprint_px": float(car_len_px), "neighbor_density": float(nd),
            "bg_texture": float(np.mean(np.hypot(gx, gy)) / 255.0)}

def candidate_geometry(obb, point, gsd_m, source="sam"):
    L, W = obb[2] * gsd_m, obb[3] * gsd_m
    from agent.tools.geometry import plausibility
    return {"cand_L_m": L, "cand_W_m": W, "cand_aspect": obb[2] / max(obb[3], 1e-6),
            "cand_center_off": math.hypot(obb[0] - point[0], obb[1] - point[1]) * gsd_m,
            "cand_plausible": float(plausibility(obb, gsd_m)["plausible"]),
            "src_fallback_or_corrected": float(source in ("fallback", "corrected"))}

def suspected_failure(d):
    """Rule-based hypothesis (shown to the human; the human's category overrides it in memory)."""
    reasons = []
    if d["cand_W_m"] > 2.3 and d["shadow_ratio"] > 0.12:
        cat = "Shadow inclusion"; reasons.append(f"box width {d['cand_W_m']:.2f} m with {100*d['shadow_ratio']:.0f}% dark pixels nearby")
    elif d["cand_L_m"] > 6.5 or d["cand_W_m"] > 2.6:
        cat = "Segmentation leakage"; reasons.append(f"box {d['cand_L_m']:.1f} x {d['cand_W_m']:.1f} m exceeds car range")
    elif d["clip_hi_frac"] + d["clip_lo_frac"] > 0.05:
        cat = "Intensity clipping"; reasons.append(f"{100*(d['clip_hi_frac']+d['clip_lo_frac']):.1f}% pixels clipped")
    elif d["local_contrast"] < 0.06 or d["dynamic_range"] < 0.25:
        cat = "Low local contrast"; reasons.append(f"local contrast {d['local_contrast']:.3f}, dynamic range {d['dynamic_range']:.2f}")
    elif d["neighbor_density"] >= 3:
        cat = "Dense crowding"; reasons.append(f"{int(d['neighbor_density'])} neighbouring cars within 2 car lengths")
    elif d["cand_aspect"] < 1.5:
        cat = "Orientation error"; reasons.append(f"near-square box (aspect {d['cand_aspect']:.2f}) gives no reliable heading")
    elif d["cand_L_m"] < 3.0 or d["cand_W_m"] < 1.3:
        cat = "Width/length underestimation"; reasons.append(f"box {d['cand_L_m']:.1f} x {d['cand_W_m']:.1f} m below car range")
    else:
        cat = "None suspected"; reasons.append("geometry within physical car range")
    if d["is_grayscale"]:
        reasons.append("grayscale imagery")
    if d["src_fallback_or_corrected"]:
        reasons.append("Label Refiner used a fallback/corrected box")
    return cat, "; ".join(reasons)

def descriptor_vector(d):
    """Normalized feature vector for the learning policy (fixed order = FEATURE_NAMES)."""
    scale = {"chroma_mean": 30.0, "footprint_px": 40.0, "neighbor_density": 5.0, "cand_L_m": 5.0, "cand_W_m": 2.0,
             "cand_aspect": 3.0, "cand_center_off": 1.0, "local_contrast": 0.2, "bg_texture": 0.3, "shadow_ratio": 0.3}
    return np.array([d[k] / scale.get(k, 1.0) for k in FEATURE_NAMES], dtype=np.float64)

def diagnose(img, point, obb, gsd_m, car_len_px, neighbor_points=(), source="sam"):
    d = image_condition(img, point, car_len_px, neighbor_points)
    d.update(candidate_geometry(obb, point, gsd_m, source))
    cat, why = suspected_failure(d)
    return {"descriptors": d, "suspected_failure": cat, "explanation": why}
