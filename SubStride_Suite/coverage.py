"""Spatial coverage of deformable sampling points (what the C-floor does and does not guarantee).

Native MSDeformAttn samples level l at  p = c + (dp / N) * (b_l / 2),  with learnable offsets dp and
b_l = wh. C-floor replaces the scale by  b_l = sqrt(wh^2 + (kappa * s_l)^2) >= kappa * s_l.

That is a lower bound on the SCALE only. The points themselves satisfy
    |p - c| = |dp| / N * b_l / 2,
so their spread is bounded below only if |dp| is: dp -> 0 gives p -> c for any b_l, and the point pattern can
collapse onto the reference centre with the floor on (see test_floor_bounds_the_scale_not_the_points).
What the floor does guarantee: for a fixed offset pattern (e.g. the native grid initialisation, |dp|_inf = k for
point k), the pattern is never shrunk below kappa * s_l / 2 * k / N. Whether training then shrinks dp to undo
the floor is an empirical question, measured here on trained checkpoints:

  radius     median |p - c|_inf over the points, in strides of the level
  extent     largest side of the points' bounding box, in strides
  nn_gap     median / min distance from each point to its nearest other point, in strides
  cells      distinct grid cells reached by the bilinear kernels of the points (zero padding excluded)
  eff_cells  exp(entropy) of the attention mass spread over those cells (1 = all mass on one cell)
  offset     median |dp|_inf, the learnable part with the scale divided out (native init: 1..N, median 2.5)
"""

import numpy as np


def cell_mass(loc, aw, shape):
    """Attention mass per grid cell under bilinear sampling with align_corners=False and zero padding.

    loc (P, 2) normalized xy in [0, 1], aw (P,) weights, shape (H, W). Returns {(row, col): mass}."""
    H, W = shape
    u = loc[:, 0] * W - 0.5
    v = loc[:, 1] * H - 0.5
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - x0, v - y0
    mass = {}
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            k = wx * wy  # bilinear kernel weight; < 1e-6 is rounding of a point that sits on a cell centre
            w = aw * k
            cx, cy = x0 + dx, y0 + dy
            ok = (k > 1e-6) & (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
            for r, c, m in zip(cy[ok], cx[ok], w[ok]):
                mass[(int(r), int(c))] = mass.get((int(r), int(c)), 0.0) + float(m)
    return mass


def point_coverage(loc, centre, aw, shape, scale=None, n_points=None):
    """Coverage statistics of one query on one level (see module docstring).

    loc (P, 2) normalized xy of all heads x points of the level, centre (2,), aw (P,) attention weights,
    shape (H, W) of the level. scale (2,) is the normalized b_l actually used (wh, or the floored footprint) and
    n_points the N of the offset parametrisation; both are needed only for `offset`."""
    loc, centre, aw = np.asarray(loc, float), np.asarray(centre, float), np.asarray(aw, float)
    H, W = shape
    stride = np.array([1.0 / W, 1.0 / H])  # one cell in normalized units
    d = (loc - centre[None]) / stride[None]  # P, 2 in strides
    out = dict(radius=float(np.median(np.abs(d).max(-1))),
               extent=float((d.max(0) - d.min(0)).max()) if len(d) else 0.0)
    if len(d) > 1:
        dist = np.sqrt(((d[:, None] - d[None]) ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        nn = dist.min(1)
        out.update(nn_gap=float(np.median(nn)), min_gap=float(nn.min()))
    else:
        out.update(nn_gap=0.0, min_gap=0.0)
    mass = cell_mass(loc, aw, shape)
    m = np.array(list(mass.values()))
    out["cells"] = len(mass)
    p = m / m.sum() if m.sum() > 0 else m
    out["eff_cells"] = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())) if len(p) else 0.0
    if scale is not None and n_points:
        half = np.maximum(np.asarray(scale, float) * 0.5 / n_points, 1e-12)
        out["offset"] = float(np.median(np.abs((loc - centre[None]) / half[None]).max(-1)))
    return out


def floored_scale(wh, shape, floor, kappa):
    """The normalized footprint b_l of one level, exactly as SSGDecoder._cross / FineBranch compute it."""
    wh = np.asarray(wh, float)
    if not floor:
        return wh
    H, W = shape
    return np.sqrt(wh ** 2 + np.array([kappa / W, kappa / H]) ** 2)


KEYS = ("radius", "extent", "nn_gap", "min_gap", "cells", "eff_cells", "offset")
