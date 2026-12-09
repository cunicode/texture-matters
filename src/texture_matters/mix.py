"""Goal 3: blend several photos into ONE material.

Each photo is turned into a PBR material (image_to_pbr), then the materials are
mixed with organic, height-aware masks: a smooth random field decides where each
material dominates, and higher relief pokes through its neighbours (like rock
showing through soil). Maps stay consistent because one set of weights blends
all of them; normals are blended as vectors, not as colours.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from . import ops
from .material import Material


def _resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if a.shape[1] == size[0] and a.shape[0] == size[1]:
        return a
    chans = [np.asarray(Image.fromarray(a[..., c] if a.ndim == 3 else a).resize(size, Image.LANCZOS)) for c in range(a.shape[2] if a.ndim == 3 else 1)]
    return np.stack(chans, -1) if a.ndim == 3 else chans[0]


def _fit(mat: Material, size: tuple[int, int]) -> Material:
    return Material(**{k: _resize(getattr(mat, k), size) for k in ("albedo", "normal", "roughness", "metallic", "height", "ao")}, meta=mat.meta)


def blend_weights(materials: list[Material], seed: int, scale: float, height_bias: float, softness: float, wrap: bool, proportions: list[float] | None) -> np.ndarray:
    h, w = materials[0].height.shape
    rng = np.random.default_rng(seed)
    sigma = max(2.0, scale * max(h, w))
    scores = []
    for i, m in enumerate(materials):
        field = ops._blur(rng.standard_normal((h, w)).astype(np.float32), sigma, wrap)
        field = (field - field.mean()) / (field.std() + 1e-8)
        relief = (m.height - m.height.mean()) / (m.height.std() + 1e-8)
        s = field + height_bias * relief
        if proportions:
            s = s + np.log(max(proportions[i], 1e-6)) * softness
        scores.append(s)
    s = np.stack(scores) / max(softness, 1e-3)
    s -= s.max(0, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(0, keepdims=True)).astype(np.float32)  # (N, H, W)


def mix(
    materials: list[Material],
    seed: int = 0,
    scale: float = 0.12,
    height_bias: float = 0.6,
    softness: float = 0.35,
    wrap: bool = False,
    proportions: list[float] | None = None,
    size: tuple[int, int] | None = None,
) -> Material:
    """Blend materials into one.

    scale:       size of the blobs as a fraction of the image (smaller = finer mix)
    height_bias: how much higher relief wins over the random field (0 = pure noise)
    softness:    edge softness; low = crisp borders, high = smooth gradients
    wrap:        the inputs tile; make the blend tile too
    proportions: rough share of each material (default: equal)
    """
    if not materials:
        raise ValueError("need at least one material")
    size = size or materials[0].size
    ms = [_fit(m, size) for m in materials]
    if len(ms) == 1:
        return ms[0]
    wt = blend_weights(ms, seed, scale, height_bias, softness, wrap, proportions)

    def comb(name: str) -> np.ndarray:
        a = np.stack([getattr(m, name) for m in ms])
        ww = wt[..., None] if a.ndim == 4 else wt
        return (a * ww).sum(0).astype(np.float32)

    nxy = np.stack([m.normal[..., :2] * 2 - 1 for m in ms])
    nxy = (nxy * wt[..., None]).sum(0)
    nz = np.sqrt(np.clip(1 - (nxy**2).sum(-1, keepdims=True), 1e-4, None))
    n = np.concatenate([nxy, nz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)

    return Material(
        albedo=comb("albedo"),
        normal=(n * 0.5 + 0.5).astype(np.float32),
        roughness=comb("roughness"),
        metallic=comb("metallic"),
        height=comb("height"),
        ao=comb("ao"),
        meta={"mix": [m.meta.get("source") for m in materials], "mix_seed": seed, "seamless": wrap},
    )
