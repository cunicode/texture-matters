"""Marigold backend (prs-eth, diffusers): learned de-lit albedo, roughness, metallic and normals.

Install with: pip install "texture-matters[marigold]"
Model (downloaded on first use, around 2 GB in fp16):
- prs-eth/marigold-iid-appearance-v1-1: albedo, roughness, metallicity (CreativeML Open RAIL++-M)

Height and normals come from the depth backend (Depth Anything + luminance detail),
or from the classic estimate when transformers isn't installed. We tried
Marigold-Normals, but it is a scene-level model: on close-up texture photos it
predicts one tilted plane with almost no surface detail.
A CUDA GPU is strongly recommended. MPS works but is slow, and the CPU is very slow.
"""

from __future__ import annotations

import numpy as np

from .. import ops
from ..material import normalize, to_pil
from ._device import pick_device, wrap_pad

IID_MODEL = "prs-eth/marigold-iid-appearance-v1-1"
_PIPES: dict = {}


def _load(kind: str, device: str):
    key = (kind, device)
    if key in _PIPES:
        return _PIPES[key]
    import diffusers
    import torch

    dtype = torch.float16 if device == "cuda" else torch.float32
    kwargs = {"torch_dtype": dtype}
    if dtype == torch.float16:
        kwargs["variant"] = "fp16"
    pipe = diffusers.MarigoldIntrinsicsPipeline.from_pretrained(IID_MODEL, **kwargs)
    if _low_vram(device):
        # keep weights in RAM and move each sub-model to the GPU only while it runs
        _PIPES.clear()
        torch.cuda.empty_cache()
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
        _PIPES[key] = pipe
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _low_vram(device: str) -> bool:
    """Offload when asked (TM_LOWVRAM=1) or when less than 6 GB of VRAM is free."""
    import os

    if device != "cuda":
        return False
    flag = os.environ.get("TM_LOWVRAM")
    if flag is not None:
        return flag not in ("0", "false", "")
    import torch

    free, _ = torch.cuda.mem_get_info()
    return free < 6 * 1024**3


def _intrinsics(rgb: np.ndarray, device: str, steps: int | None, ensemble: int) -> dict[str, np.ndarray]:
    pipe = _load("iid", device)
    out = pipe(to_pil(rgb), num_inference_steps=steps, ensemble_size=ensemble, output_type="np")
    pred = out.prediction  # [T, H, W, 3] for one image
    props = pipe.target_properties
    maps: dict[str, np.ndarray] = {}
    for name, img in zip(props["target_names"], pred):
        space = props[name].get("prediction_space", "srgb")
        if space == "stack":
            for i, sub in enumerate(props[name]["sub_target_names"]):
                if sub is None:
                    continue
                ch = img[..., i]
                if props[sub].get("prediction_space") == "linear" and props[sub].get("up_to_scale"):
                    ch = ch / max(float(ch.max()), 1e-6)
                maps[sub] = np.clip(ch, 0, 1).astype(np.float32)
        else:
            if space == "linear":
                if props[name].get("up_to_scale"):
                    img = img / max(float(img.max()), 1e-6)
                img = np.clip(img, 0, 1) ** (1 / 2.2)  # store albedo as sRGB
            maps[name] = np.clip(img, 0, 1).astype(np.float32)
    return maps


def height_from_normals(normal: np.ndarray, wrap: bool = False) -> np.ndarray:
    """Integrate a normal map into a height map with a Poisson solve (FFT, periodic boundary)."""
    n = normal * 2.0 - 1.0
    nz = np.clip(n[..., 2], 0.1, None)
    gx = -n[..., 0] / nz          # dh/dx (x right)
    gy = n[..., 1] / nz           # dh/drow (rows grow downward, normal y is up)
    h, w = gx.shape
    fx = np.fft.fftfreq(w)[None, :]
    fy = np.fft.fftfreq(h)[:, None]
    denom = (2j * np.pi * fx) ** 2 + (2j * np.pi * fy) ** 2
    denom[0, 0] = 1.0
    num = 2j * np.pi * fx * np.fft.fft2(gx) + 2j * np.pi * fy * np.fft.fft2(gy)
    hgt = np.real(np.fft.ifft2(num / denom))
    # integration drifts at large scales (and the solve is periodic): keep surface relief only
    hgt = hgt - ops._blur(hgt, max(h, w) / 6.0, True)
    return normalize(hgt)


def estimate(
    rgb: np.ndarray,
    wrap: bool = False,
    device: str | None = None,
    steps: int | None = None,
    ensemble: int = 1,
    depth_model: str = "da3",
    detail_mix: float = 0.25,
) -> dict[str, np.ndarray]:
    device = pick_device(device)
    src, crop = wrap_pad(rgb) if wrap else (rgb, (slice(None), slice(None)))
    iid = {k: v[crop] for k, v in _intrinsics(src, device, steps, ensemble).items()}

    # free the Marigold weights before the depth model loads (8 GB cards)
    _PIPES.clear()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
    try:
        from .depth import estimate as relief

        height = relief(rgb, wrap=wrap, device=device, depth_model=depth_model, detail_mix=detail_mix)["height"]
    except ImportError:
        from .classic import estimate as relief

        height = relief(rgb, wrap=wrap)["height"]
    maps = {"height": height}
    if "albedo" in iid:
        maps["albedo"] = iid["albedo"]
    if "roughness" in iid:
        maps["roughness"] = iid["roughness"]
    if "metallicity" in iid:
        maps["metallic"] = iid["metallicity"]
    return maps
