"""RECLAIM repair-tool library: named, individually callable repair ACTIONS composed from the
preprocessing, segmentation and geometry tools. Every action returns a Candidate in ORIGINAL tile
coordinates plus the executed step sequence and a compute-cost estimate.

Compute cost units: 1.0 = one SAM image-encoder pass; 0.05 = one SAM decoder call; 0.01 = classical op.
"""
import math, time
from dataclasses import dataclass, field
import numpy as np
from reclaim_io import canon
from agent.tools import preprocess as P, geometry as G
from agent.tools.segmentation import local_contour_segment

@dataclass
class Context:
    tile_id: str
    img: np.ndarray
    point: tuple
    original_obb: list
    gsd_m: float
    car_len_px: float
    neighbor_obbs: list = field(default_factory=list)
    adapter: object = None   # LabelRefinerAdapter (SAM); None -> SAM actions unavailable

@dataclass
class Candidate:
    action: str
    obb: list
    steps: list
    compute_cost: float
    mask: object = None
    ok: bool = True
    note: str = ""

def _sam_view(ctx, view):
    vimg = P.make_view(ctx.img, view)
    enc_new = (ctx.tile_id, view) not in ctx.adapter.sam._cache
    ctx.adapter.sam.set((ctx.tile_id, view), vimg)
    return vimg, (1.0 if enc_new else 0.0)

def a_keep(ctx):
    return Candidate("keep_original", list(ctx.original_obb), ["keep"], 0.0)

def make_lr_view(view):
    def f(ctx):
        _, c = _sam_view(ctx, view)
        h, w = ctx.img.shape[:2]
        obb = ctx.adapter.two_pass(ctx.point[0], ctx.point[1], w, h)
        if obb is None:
            return Candidate(f"lr_two_pass@{view}", list(ctx.original_obb), [view, "label_refiner.two_pass_box", "rejected->keep"], c + 0.1, ok=False)
        return Candidate(f"lr_two_pass@{view}", obb, [view, "label_refiner.two_pass_box", "center_on_point"], c + 0.1)
    f.__name__ = f"lr_two_pass@{view}"
    return f

def _best_plausible(masks, ctx, fitter="minarearect"):
    best, bscore = None, -1e9
    for m in masks:
        m = G.largest_component(m, ctx.point)
        ob = G.fit_minarearect(m) if fitter == "minarearect" else G.fit_pca(m)
        if ob is None:
            continue
        pl = G.plausibility(ob, ctx.gsd_m)
        # score: plausibility + closeness of size to typical car + centre near the point
        dl = abs(pl["L_m"] - G.TYPICAL_M[0]) / G.TYPICAL_M[0] + abs(pl["W_m"] - G.TYPICAL_M[1]) / G.TYPICAL_M[1]
        dc = math.hypot(ob[0] - ctx.point[0], ob[1] - ctx.point[1]) / ctx.car_len_px
        s = (2.0 if pl["plausible"] else 0.0) - dl - dc
        if s > bscore:
            best, bscore = (ob, m), s
    return best

def a_sam_multimask_clahe(ctx):
    _, c = _sam_view(ctx, "clahe")
    masks, _, _ = ctx.adapter.sam.predict([ctx.point], [1], multimask=True)
    b = _best_plausible(masks, ctx)
    if b is None:
        return Candidate("sam_multimask_plausible@clahe", list(ctx.original_obb), ["clahe", "sam_multimask", "none->keep"], c + 0.05, ok=False)
    return Candidate("sam_multimask_plausible@clahe", G.recenter(b[0], ctx.point), ["clahe", "sam_multimask(3)", "plausibility_select", "center_on_point"], c + 0.05, mask=b[1])

def a_sam_alt_points(ctx):
    """Alternative point prompting: positives at the point and +-L/4 along the current box axis."""
    _, c = _sam_view(ctx, "original")
    th = ctx.original_obb[4]; d = 0.25 * ctx.car_len_px
    pts = [ctx.point, (ctx.point[0] + d * math.cos(th), ctx.point[1] + d * math.sin(th)),
           (ctx.point[0] - d * math.cos(th), ctx.point[1] - d * math.sin(th))]
    masks, _, _ = ctx.adapter.sam.predict(pts, [1, 1, 1], multimask=True)
    b = _best_plausible(masks, ctx)
    if b is None:
        return Candidate("sam_alt_axis_points", list(ctx.original_obb), ["sam_alt_points", "none->keep"], c + 0.05, ok=False)
    return Candidate("sam_alt_axis_points", G.recenter(b[0], ctx.point), ["axis_point_prompts(3)", "sam_multimask", "plausibility_select", "center_on_point"], c + 0.05, mask=b[1])

def a_sam_negative_flanks(ctx):
    """Negative prompting: negatives on both flanks perpendicular to the axis at ~0.9 x typical width
    (shadow/neighbour exclusion)."""
    _, c = _sam_view(ctx, "original")
    th = ctx.original_obb[4]; wpx = G.TYPICAL_M[1] / ctx.gsd_m
    nx, ny = -math.sin(th), math.cos(th); o = 0.9 * wpx
    pts = [ctx.point, (ctx.point[0] + o * nx, ctx.point[1] + o * ny), (ctx.point[0] - o * nx, ctx.point[1] - o * ny)]
    masks, _, _ = ctx.adapter.sam.predict(pts, [1, 0, 0], multimask=True)
    b = _best_plausible(masks, ctx)
    if b is None:
        return Candidate("sam_negative_flanks", list(ctx.original_obb), ["sam_negative_flanks", "none->keep"], c + 0.05, ok=False)
    return Candidate("sam_negative_flanks", G.recenter(b[0], ctx.point), ["negative_flank_prompts(2)", "sam_multimask", "plausibility_select", "center_on_point"], c + 0.05, mask=b[1])

def _point_mask(ctx):
    _, c = _sam_view(ctx, "original")
    return ctx.adapter.point_mask(ctx.point[0], ctx.point[1]), c + 0.05

def a_shadow_exclusion(ctx):
    m, c = _point_mask(ctx)
    m2 = G.shadow_exclusion(G.largest_component(m, ctx.point), ctx.img, ctx.point)
    ob = G.fit_minarearect(m2)
    if ob is None:
        return Candidate("shadow_exclusion_refit", list(ctx.original_obb), ["point_mask", "shadow_exclusion", "fail->keep"], c + 0.02, ok=False)
    return Candidate("shadow_exclusion_refit", G.recenter(ob, ctx.point), ["label_refiner.point_mask", "shadow_exclusion", "morph_cleanup", "minAreaRect", "center_on_point"], c + 0.02, mask=m2)

def a_symmetric_refit(ctx):
    m, c = _point_mask(ctx)
    m = G.morph_cleanup(G.largest_component(m, ctx.point), 1)
    ob = G.fit_symmetric(m, ctx.point)
    if ob is None:
        return Candidate("symmetric_pca_refit", list(ctx.original_obb), ["point_mask", "fail->keep"], c + 0.02, ok=False)
    return Candidate("symmetric_pca_refit", ob, ["label_refiner.point_mask", "morph_cleanup", "symmetric_PCA_fit(p95)"], c + 0.02, mask=m)

def a_contour_local_clahe(ctx):
    v = P.make_view(ctx.img, "clahe")
    m = G.morph_cleanup(local_contour_segment(v, ctx.point, ctx.car_len_px), 1)
    ob = G.fit_minarearect(m)
    if ob is None or not G.plausibility(ob, ctx.gsd_m)["plausible"]:
        return Candidate("contour_local@clahe", list(ctx.original_obb), ["clahe", "local_otsu_contour", "implausible->keep"], 0.02, ok=False, mask=m)
    return Candidate("contour_local@clahe", G.recenter(ob, ctx.point), ["clahe", "local_otsu_contour", "minAreaRect", "center_on_point"], 0.02, mask=m)

def a_size_prior_clamp(ctx):
    """Width/length correction toward the median size of plausible neighbouring boxes (same tile),
    clamped into the GSD-scaled physical range. Keeps centre and orientation."""
    sizes = [(o[2], o[3]) for o in ctx.neighbor_obbs if G.plausibility(o, ctx.gsd_m)["plausible"]]
    ref = (float(np.median([s[0] for s in sizes])), float(np.median([s[1] for s in sizes]))) if len(sizes) >= 3 else None
    return Candidate("size_prior_clamp", G.clamp_size(ctx.original_obb, ctx.gsd_m, ref),
                     ["neighbour_median_size" if ref else "physical_range_only", "clamp_L_W"], 0.01)

ACTIONS = {
    "keep_original": a_keep,
    "lr_two_pass@clahe": make_lr_view("clahe"),
    "lr_two_pass@gamma_correction": make_lr_view("gamma_correction"),
    "lr_two_pass@percentile_norm": make_lr_view("percentile_norm"),
    "lr_two_pass@gray_to_rgb_variants": make_lr_view("gray_to_rgb_variants"),
    "sam_multimask_plausible@clahe": a_sam_multimask_clahe,
    "sam_alt_axis_points": a_sam_alt_points,
    "sam_negative_flanks": a_sam_negative_flanks,
    "shadow_exclusion_refit": a_shadow_exclusion,
    "symmetric_pca_refit": a_symmetric_refit,
    "contour_local@clahe": a_contour_local_clahe,
    "size_prior_clamp": a_size_prior_clamp,
}
REPAIR_ACTIONS = [a for a in ACTIONS if a != "keep_original"]

def run_action(name, ctx):
    t0 = time.time()
    c = ACTIONS[name](ctx)
    c.note = (c.note + f" wall={time.time() - t0:.2f}s").strip()
    return c
