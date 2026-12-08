"""Depth backend: monocular depth for surface relief.

Models (choose with depth_model / --depth-model):
  da3       Depth Anything 3 Mono Large (default). pip install "texture-matters[da3]"
  v2-large  Depth Anything V2 Large (transformers)
  v2-small  Depth Anything V2 Small (transformers, fastest, lowest detail)
  marigold  Marigold Depth v1.1 (diffusers, Stable Diffusion based, slow, very sharp)

The settings follow what worked on an 8 GB RTX 2070 in depht_labs: one
single pass (tiling leaves seams), DA3 at up to 2044 px, and fp16 forced on
pre-Ampere GPUs. Those GPUs report bf16 support but only emulate it, and run
out of memory above about 1036 px.

detail_mix adds micro relief from photo shading as a frequency split: depth
supplies all large and medium shapes, and luminance only adds scales finer than
about 1/128 of the image (sand grain, pores, fibres). Depth models smooth those
away on close-up textures. 0 means geometry from depth only.
Albedo and roughness come from the classic operations.
"""

from __future__ import annotations

import sys

import numpy as np
from PIL import Image

from .. import ops
from ..material import normalize, to_pil
from ._device import pick_device, wrap_pad

MODELS = {
    "da3": "depth-anything/DA3MONO-LARGE",
    "v2-large": "depth-anything/Depth-Anything-V2-Large-hf",
    "v2-small": "depth-anything/Depth-Anything-V2-Small-hf",
    "marigold": "prs-eth/marigold-depth-v1-1",
}
MARIGOLD_RES = 1024  # processing resolution; 768 is the model default
DA3_MAX_RES = 2044  # max single-pass size on an 8 GB card in fp16
_CACHE: dict = {}


def _da3(device: str):
    if "da3" not in _CACHE:
        import torch
        from depth_anything_3.api import DepthAnything3

        if device == "cuda" and torch.cuda.get_device_capability() < (8, 0):
            torch.cuda.is_bf16_supported = lambda *a, **k: False  # use fp16 instead of emulated bf16
        _CACHE["da3"] = DepthAnything3.from_pretrained(MODELS["da3"]).to(device).eval()
    return _CACHE["da3"]


def _v2(name: str, device: str):
    if name not in _CACHE:
        from transformers import pipeline

        _CACHE[name] = pipeline("depth-estimation", model=MODELS[name], device=device)
    return _CACHE[name]


def _marigold(device: str):
    if "marigold" not in _CACHE:
        import diffusers
        import torch

        half = device == "cuda"
        kw = {"torch_dtype": torch.float16, "variant": "fp16"} if half else {}
        pipe = diffusers.MarigoldDepthPipeline.from_pretrained(MODELS["marigold"], **kw).to(device)
        pipe.set_progress_bar_config(disable=True)
        _CACHE["marigold"] = pipe
    return _CACHE["marigold"]


def _disparity(src: np.ndarray, model: str, device: str) -> np.ndarray:
    """Relative nearness (larger = nearer = higher), at the size of src."""
    h, w = src.shape[:2]
    if model == "da3":
        net = _da3(device)
        res = min(DA3_MAX_RES, max(h, w))
        pred = net.inference([to_pil(src)], process_res=res)
        # DA3 gives depth (larger = farther). For a close-up surface, negated depth
        # detrends better than 1/depth: DA3's depth has an offset, so 1/depth curves
        # sharply near the camera and leaves bright edges (measured on LIN, 2026-12-08).
        disp = -pred.depth[0].astype(np.float32)
    elif model == "marigold":
        res = min(MARIGOLD_RES, max(h, w))
        out = _marigold(device)(to_pil(src), processing_resolution=res, ensemble_size=1, output_type="np")
        disp = -out.prediction[0, ..., 0].astype(np.float32)  # affine-invariant depth, 0 = near
    else:
        out = _v2(model, device)(to_pil(src))
        disp = out["predicted_depth"].squeeze().float().cpu().numpy()  # V2 gives disparity already
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
    return np.asarray(Image.fromarray(disp.astype(np.float32)).resize((w, h), Image.BICUBIC), dtype=np.float32)


def estimate_depth(rgb: np.ndarray, wrap: bool = False, device: str | None = None, model: str = "da3") -> np.ndarray:
    """Surface relief from monocular depth: camera tilt and large-scale shape removed, 0..1."""
    device = pick_device(device)
    if model == "da3":
        try:
            import depth_anything_3  # noqa: F401
        except ImportError:
            print('depth: DA3 not installed (pip install "texture-matters[da3]"), using v2-large', file=sys.stderr)
            model = "v2-large"
    src, crop = wrap_pad(rgb) if wrap else (rgb, (slice(None), slice(None)))
    disp = _disparity(src, model, device)[crop]
    # A texture photo is a flat surface: camera tilt and perspective show up as a
    # large ramp. Remove it so the height map holds only surface relief.
    disp = disp - _detrend(disp)
    disp = disp - ops._blur(disp, max(disp.shape) / 6.0, wrap)
    return normalize(disp)


def _detrend(z: np.ndarray) -> np.ndarray:
    """Least-squares quadratic surface fit (tilt plus perspective curvature), on a coarse grid."""
    h, w = z.shape
    step = max(1, max(h, w) // 256)
    zs = z[::step, ::step]
    ys, xs = np.mgrid[0:h:step, 0:w:step].astype(np.float32)

    def basis(x, y):
        x, y = x / w - 0.5, y / h - 0.5
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)

    coef, *_ = np.linalg.lstsq(basis(xs, ys), zs.ravel(), rcond=None)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return (basis(x, y) @ coef).reshape(h, w)


def _zscore(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / max(float(a.std()), 1e-8)


def fine_detail(rgb: np.ndarray, wrap: bool = False, cutoff: float = 1 / 128) -> np.ndarray:
    """High-pass luminance: only features smaller than `cutoff` x image size."""
    from ..material import luminance

    lum = luminance(rgb)
    return lum - ops._blur(lum, max(max(lum.shape) * cutoff, 1.0), wrap)


def estimate(
    rgb: np.ndarray,
    wrap: bool = False,
    device: str | None = None,
    depth_model: str = "da3",
    detail_mix: float = 0.25,
) -> dict[str, np.ndarray]:
    height = estimate_depth(rgb, wrap=wrap, device=device, model=depth_model)
    if detail_mix > 0:
        fine = fine_detail(rgb, wrap=wrap)
        height = normalize((1.0 - detail_mix) * _zscore(height) + detail_mix * _zscore(fine))
    return {
        "albedo": ops.delight(rgb, wrap=wrap),
        "height": height,
        "roughness": ops.roughness_from_image(rgb, wrap=wrap),
    }
