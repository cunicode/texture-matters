"""Image operations shared by all backends: de-lighting, height, normals, AO, seamless tiling.

Pass `wrap=True` when the image already tiles. Filters then wrap around the
edges, so the derived maps tile too.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .material import luminance, normalize


def _blur(x: np.ndarray, sigma: float, wrap: bool) -> np.ndarray:
    mode = "wrap" if wrap else "reflect"
    if x.ndim == 3:
        return np.stack([ndimage.gaussian_filter(x[..., c], sigma, mode=mode) for c in range(x.shape[2])], -1)
    return ndimage.gaussian_filter(x, sigma, mode=mode)


# --------------------------------------------------------------------------- albedo


def delight(rgb: np.ndarray, strength: float = 0.8, wrap: bool = False) -> np.ndarray:
    """Remove low-frequency lighting (gradients, vignetting, soft shadows).

    Divides by a heavily blurred luminance and rescales to the original mean.
    It's a classic approximation: it can't remove hard cast shadows or specular
    highlights. Use the marigold backend for real intrinsic decomposition.
    """
    h, w = rgb.shape[:2]
    sigma = max(h, w) / 8.0
    lum = luminance(rgb)
    low = _blur(lum, sigma, wrap) + 1e-4
    target = float(lum.mean())
    gain = (target / low) ** strength
    out = rgb * gain[..., None]
    # pull back extremes so highlights do not clip harshly
    out = out / max(1.0, float(np.percentile(out, 99.8)))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- height


def height_from_luminance(rgb: np.ndarray, detail: float = 0.5, wrap: bool = False) -> np.ndarray:
    """Multi-scale height estimate from luminance (bright = high).

    `detail` in [0, 1] weights fine scales against large forms.
    """
    lum = luminance(rgb)
    h, w = lum.shape
    base = max(h, w)
    sigmas = [base / 256, base / 64, base / 16]
    weights = [detail, 1.0, 1.0 - detail * 0.5]
    acc = np.zeros_like(lum)
    prev = lum
    for s, wgt in zip(sigmas, weights):
        blurred = _blur(lum, max(s, 0.5), wrap)
        acc += wgt * (prev - blurred)
        prev = blurred
    acc += 0.25 * (prev - prev.mean())
    return normalize(acc)


# --------------------------------------------------------------------------- normal


def normal_from_height(height: np.ndarray, strength: float = 4.0, wrap: bool = False) -> np.ndarray:
    """Tangent-space normal map from a height map, OpenGL convention (green = +Y up)."""
    mode = "wrap" if wrap else "reflect"
    # image rows grow downward, so +Y (up) is -row
    dx = ndimage.sobel(height, axis=1, mode=mode) / 8.0
    dy = -ndimage.sobel(height, axis=0, mode=mode) / 8.0
    scale = strength * max(height.shape) / 256.0
    nx, ny, nz = -dx * scale, -dy * scale, np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx / length, ny / length, nz / length], -1)
    return (n * 0.5 + 0.5).astype(np.float32)


def flip_green(normal: np.ndarray) -> np.ndarray:
    """Switch between OpenGL (Y+) and DirectX (Y-) normal conventions."""
    out = normal.copy()
    out[..., 1] = 1.0 - out[..., 1]
    return out


# --------------------------------------------------------------------------- AO


def ao_from_height(height: np.ndarray, radius: float = 0.02, strength: float = 0.6, wrap: bool = False) -> np.ndarray:
    """Cavity-style ambient occlusion: points lower than their surroundings get darker.

    `strength` is the darkest value subtracted from 1 in the deepest cavities.
    """
    h, w = height.shape
    acc = np.zeros_like(height)
    for mult in (0.5, 1.0, 2.0):
        s = max(radius * max(h, w) * mult, 1.0)
        acc += np.clip(_blur(height, s, wrap) - height, 0.0, None)
    peak = max(float(np.percentile(acc, 99.5)), 1e-6)
    ao = 1.0 - strength * np.clip(acc / peak, 0.0, 1.0) ** 0.8
    return ao.astype(np.float32)


# --------------------------------------------------------------------------- roughness


def roughness_from_image(rgb: np.ndarray, base: float = 0.7, contrast: float = 0.35, wrap: bool = False) -> np.ndarray:
    """Heuristic roughness: bright, smooth regions read glossier, dark crevices rougher.

    A guess, not a measurement. Override it with --roughness or use a learned backend.
    """
    lum = luminance(rgb)
    local_var = np.sqrt(np.clip(_blur(lum * lum, 2.0, wrap) - _blur(lum, 2.0, wrap) ** 2, 0, None))
    var_n = normalize(local_var)
    lum_n = normalize(lum)
    r = base + contrast * (0.6 * var_n - 0.4 * lum_n + 0.4 * (1 - lum_n) * 0.5)
    return np.clip(r, 0.02, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- seamless


def make_seamless(rgb: np.ndarray, blend: float = 0.25) -> np.ndarray:
    """Make an image tile by cross-fading it with a half-offset copy of itself.

    The centre stays original. Near the edges the offset copy, which is
    continuous across the wrap, takes over. `blend` is the width of the
    transition as a fraction of the image size.

    Every pixel is a mix of the original and the half-shifted copy, so this
    can't fully remove ghosting on strongly structured textures (bricks,
    tiles). It works well on stochastic materials: soil, stone, bark, plaster.
    """
    h, w = rgb.shape[:2]
    shifted = np.roll(rgb, (h // 2, w // 2), axis=(0, 1))

    def ramp(n: int) -> np.ndarray:
        x = np.minimum(np.arange(n), n - 1 - np.arange(n)) / (n * max(blend, 1e-3))
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)  # smoothstep

    mask = np.outer(ramp(h), ramp(w)).astype(np.float32)
    if rgb.ndim == 3:
        mask = mask[..., None]
    out = rgb * mask + shifted * (1.0 - mask)
    return out.astype(np.float32)


def tile_preview(img: np.ndarray, n: int = 3) -> np.ndarray:
    reps = (n, n, 1) if img.ndim == 3 else (n, n)
    return np.tile(img, reps)
