"""Image to Material: run a backend and fill any maps it didn't produce."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from . import ops
from .backends import get_backend
from .material import Material, load_image


def image_to_pbr(
    image: str | Path | np.ndarray,
    backend: str = "classic",
    seamless: bool = False,
    seamless_blend: float = 0.25,
    already_tiles: bool = False,
    max_size: int | None = 2048,
    normal_strength: float = 4.0,
    roughness: float | None = None,
    metallic: float | None = None,
    device: str | None = None,
    **backend_opts,
) -> Material:
    """Estimate a full PBR material from one image.

    seamless:      make the input tile before estimating, so every map tiles
    already_tiles: the input already tiles; keep it as is but wrap filters at the edges
    roughness:     fixed roughness value; overrides the backend's estimate
    metallic:      fixed metallic value; overrides the backend (default: backend or 0)
    backend_opts:  passed to the backend when it accepts them (e.g. depth_model, detail_mix)
    """
    rgb = load_image(image, max_size) if not isinstance(image, np.ndarray) else image.astype(np.float32)
    if seamless:
        rgb = ops.make_seamless(rgb, seamless_blend)
    wrap = seamless or already_tiles

    fn = get_backend(backend)
    accepted = inspect.signature(fn).parameters
    opts = {k: v for k, v in backend_opts.items() if k in accepted and v is not None}
    maps = fn(rgb, wrap=wrap, device=device, **opts)

    albedo = maps.get("albedo")
    if albedo is None:
        albedo = ops.delight(rgb, wrap=wrap)
    height = maps.get("height")
    if height is None:
        height = ops.height_from_luminance(rgb, wrap=wrap)
    normal = maps.get("normal")
    if normal is None:
        normal = ops.normal_from_height(height, normal_strength, wrap=wrap)
    rough = maps.get("roughness")
    if roughness is not None:
        rough = np.full(height.shape, roughness, np.float32)
    elif rough is None:
        rough = ops.roughness_from_image(rgb, wrap=wrap)
    metal = maps.get("metallic")
    if metallic is not None or metal is None:
        metal = np.full(height.shape, metallic or 0.0, np.float32)
    ao = ops.ao_from_height(height, wrap=wrap)

    return Material(
        albedo=albedo,
        normal=normal,
        roughness=rough,
        metallic=metal,
        height=height,
        ao=ao,
        meta={"backend": backend, "options": opts, "seamless": wrap, "source": str(image) if not isinstance(image, np.ndarray) else None},
    )


def photos_to_pbr(images: list, mix_seed: int = 0, mix_scale: float = 0.12, mix_softness: float = 0.35, mix_height_bias: float = 0.6, proportions: list[float] | None = None, **kwargs) -> Material:
    """Several photos in, one blended PBR material out (goal 3). kwargs go to image_to_pbr."""
    from .mix import mix

    mats = [image_to_pbr(im, **kwargs) for im in images]
    wrap = bool(kwargs.get("seamless") or kwargs.get("already_tiles"))
    return mix(mats, seed=mix_seed, scale=mix_scale, softness=mix_softness, height_bias=mix_height_bias, wrap=wrap, proportions=proportions)
