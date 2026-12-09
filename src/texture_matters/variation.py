"""Goal 2: a NEW variation of a material.

Patch-based synthesis (image quilting with minimum-error seams) run jointly on
every map, so albedo, normal, roughness, metallic, height and AO stay aligned.
The output has the same look as the source but a different layout; each seed
gives a different one. No model needed, runs on the CPU.

Works best on stochastic materials (soil, stone, bark, plaster, fabric). Strongly
structured ones (bricks, tiles) get their pattern broken up.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import ops
from .material import Material

# channel layout of the stacked material
_SLICES = {"albedo": slice(0, 3), "normal": slice(3, 5), "roughness": slice(5, 6), "metallic": slice(6, 7), "height": slice(7, 8), "ao": slice(8, 9)}
_GUIDE = np.array([1, 1, 1, 0.5, 0.5, 0.5, 0, 1.5, 0], np.float32)  # what a patch is matched on


def stack(mat: Material) -> np.ndarray:
    n = mat.normal * 2 - 1
    return np.concatenate(
        [mat.albedo, n[..., :2], mat.roughness[..., None], mat.metallic[..., None], mat.height[..., None], mat.ao[..., None]], -1
    ).astype(np.float32)


def unstack(s: np.ndarray, meta: dict) -> Material:
    xy = s[..., _SLICES["normal"]] * 1.0
    z = np.sqrt(np.clip(1 - (xy**2).sum(-1, keepdims=True), 1e-4, None))
    n = np.concatenate([xy, z], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    g = lambda k: np.clip(s[..., _SLICES[k]][..., 0], 0, 1).astype(np.float32)  # noqa: E731
    return Material(
        albedo=np.clip(s[..., _SLICES["albedo"]], 0, 1).astype(np.float32),
        normal=(n * 0.5 + 0.5).astype(np.float32),
        roughness=g("roughness"),
        metallic=g("metallic"),
        height=g("height"),
        ao=g("ao"),
        meta=meta,
    )


def _min_cut(err: np.ndarray) -> np.ndarray:
    """Cheapest top-to-bottom path through `err` (rows x cols). Returns the column of the cut per row."""
    h, w = err.shape
    cost = err.copy()
    for i in range(1, h):
        prev = cost[i - 1]
        best = np.minimum(prev, np.minimum(np.r_[np.inf, prev[:-1]], np.r_[prev[1:], np.inf]))
        cost[i] += best
    path = np.empty(h, int)
    path[-1] = int(np.argmin(cost[-1]))
    for i in range(h - 2, -1, -1):
        j = path[i + 1]
        lo, hi = max(j - 1, 0), min(j + 2, w)
        path[i] = lo + int(np.argmin(cost[i, lo:hi]))
    return path


def quilt(src: np.ndarray, out_hw: tuple[int, int], patch: int, overlap: int, rng: np.random.Generator, candidates: int = 300, tol: float = 0.1) -> np.ndarray:
    H, W, C = src.shape
    patch = max(8, min(patch, H // 2, W // 2))
    overlap = max(2, min(overlap, patch // 2))
    step = patch - overlap
    oh, ow = out_hw
    ny, nx = -(-(oh - overlap) // step), -(-(ow - overlap) // step)
    out = np.zeros((ny * step + overlap, nx * step + overlap, C), np.float32)

    guide = src * _GUIDE
    win_g = sliding_window_view(guide, (patch, patch), axis=(0, 1))  # (H-p+1, W-p+1, C, p, p)
    win_s = sliding_window_view(src, (patch, patch), axis=(0, 1))
    gl, gt = win_g[..., :overlap], win_g[..., :overlap, :]            # left / top strips (views)
    vy, vx = H - patch + 1, W - patch + 1

    for by in range(ny):
        for bx in range(nx):
            y0, x0 = by * step, bx * step
            if by == 0 and bx == 0:
                cy, cx = int(rng.integers(vy)), int(rng.integers(vx))
            else:
                ys, xs = rng.integers(vy, size=candidates), rng.integers(vx, size=candidates)
                err = np.zeros(candidates, np.float32)
                if bx:
                    ex = out[y0 : y0 + patch, x0 : x0 + overlap] * _GUIDE                 # (p, o, C)
                    err += ((gl[ys, xs].transpose(0, 2, 3, 1) - ex) ** 2).sum((1, 2, 3))   # (N, p, o, C)
                if by:
                    ex = out[y0 : y0 + overlap, x0 : x0 + patch] * _GUIDE
                    err += ((gt[ys, xs].transpose(0, 2, 3, 1) - ex) ** 2).sum((1, 2, 3))
                ok = np.flatnonzero(err <= err.min() * (1 + tol) + 1e-9)
                k = int(rng.choice(ok))
                cy, cx = int(ys[k]), int(xs[k])
            new = win_s[cy, cx].transpose(1, 2, 0)  # (p, p, C)
            mask = np.ones((patch, patch), bool)
            if bx:
                e = (((new[:, :overlap] - out[y0 : y0 + patch, x0 : x0 + overlap]) * _GUIDE) ** 2).sum(-1)
                cut = _min_cut(e)
                mask[:, :overlap] &= np.arange(overlap)[None, :] >= cut[:, None]
            if by:
                e = (((new[:overlap] - out[y0 : y0 + overlap, x0 : x0 + patch]) * _GUIDE) ** 2).sum(-1)
                cut = _min_cut(e.T)
                mask[:overlap] &= np.arange(overlap)[:, None] >= cut[None, :]
            region = out[y0 : y0 + patch, x0 : x0 + patch]
            region[mask] = new[mask]
    return out[:oh, :ow]


def vary(
    mat: Material,
    seed: int = 0,
    size: tuple[int, int] | None = None,
    patch: int | None = None,
    tileable: bool = True,
) -> Material:
    """Synthesize a new material that looks like `mat`.

    size:     output (width, height); default: same as the source
    patch:    patch size in px; bigger keeps more large structure (default: size/8)
    tileable: make the result tile (cross-fade, like ops.make_seamless)
    """
    w, h = size or mat.size
    patch = patch or max(32, min(mat.size) // 8)
    rng = np.random.default_rng(seed)
    out = quilt(stack(mat), (h, w), patch, max(4, patch // 4), rng)
    if tileable:
        out = ops.make_seamless(out, 0.2)
    meta = {**mat.meta, "variation": {"seed": seed, "patch": patch, "tileable": tileable}, "seamless": tileable or mat.meta.get("seamless", False)}
    return unstack(out, meta)
