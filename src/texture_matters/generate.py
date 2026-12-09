"""Novel generation: tileable textures and new materials from a diffusion model.

Instead of cross-fading pixels, a Stable Diffusion model *draws* the texture:

  tiling     every Conv2d in the UNet and VAE uses circular padding, so the model
             sees the image as a torus and what it draws tiles seamlessly.
  variation  img2img on one photo (circular). `strength` sets how far it may
             drift from the photo: low = same material re-drawn and made tileable,
             high = a new material in the same family.
  mix        several photos are encoded with an IP-Adapter and their image
             embeddings are averaged. The model then draws a new texture that
             combines their character, from noise (optionally steered by a prompt).

The result is an sRGB, tileable image. Feed it to `image_to_pbr(..., already_tiles=True)`
(chord, marigold, ...) for the maps. Models: SDXL (CreativeML Open RAIL++-M),
IP-Adapter (Apache-2.0). GPU strongly recommended (about 10 GB for SDXL at 1024;
low VRAM offloads automatically).

Install with: pip install "texture-matters[generate]"
"""

from __future__ import annotations

import numpy as np
from PIL import Image

MODELS = {
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", ("h94/IP-Adapter", "sdxl_models", "ip-adapter_sdxl.safetensors")),
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-v1-5", ("h94/IP-Adapter", "models", "ip-adapter_sd15.safetensors")),
}
BASE_PROMPT = "seamless tileable material texture, top-down flat view, even diffuse lighting, no shadows, highly detailed, sharp"
NEGATIVE = "seam, border, frame, vignette, perspective, strong shadow, specular highlight, text, watermark, blurry"
_PIPES: dict = {}


def set_tiling(*modules, on: bool = True) -> int:
    """Switch every Conv2d in the given modules to circular padding (or back). Returns how many were changed."""
    import torch.nn as nn

    n = 0
    for mod in modules:
        for m in mod.modules():
            if isinstance(m, nn.Conv2d):
                m.padding_mode = "circular" if on else "zeros"
                n += 1
    return n


def average_embeds(embeds: list[list], weights: list[float] | None = None) -> list:
    """Weighted mean of IP-Adapter embeds. `embeds[i]` is the per-adapter list for image i."""
    import torch

    w = torch.tensor(weights or [1.0] * len(embeds), dtype=torch.float32)
    w = w / w.sum()
    out = []
    for per_adapter in zip(*embeds):
        stacked = torch.stack(list(per_adapter))
        out.append((stacked * w.view(-1, *[1] * (stacked.dim() - 1)).to(stacked)).sum(0))
    return out


def _square(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    s = min(img.size)
    left, top = (img.width - s) // 2, (img.height - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def _load(model: str, device: str, ip_adapter: bool):
    key = (model, device, ip_adapter)
    if key in _PIPES:
        return _PIPES[key]
    import torch
    from diffusers import AutoPipelineForText2Image

    from .backends.marigold import _low_vram

    repo, (ip_repo, ip_sub, ip_weight) = MODELS[model]
    kwargs = {"torch_dtype": torch.float16, "variant": "fp16"} if device == "cuda" else {"torch_dtype": torch.float32}
    pipe = AutoPipelineForText2Image.from_pretrained(repo, **kwargs)
    if ip_adapter:
        pipe.load_ip_adapter(ip_repo, subfolder=ip_sub, weight_name=ip_weight)
    set_tiling(pipe.unet, pipe.vae)
    pipe.set_progress_bar_config(disable=True)
    if _low_vram(device):
        _PIPES.clear()
        torch.cuda.empty_cache()
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
        _PIPES[key] = pipe
    return pipe


def generate(
    images: list[Image.Image] | None = None,
    prompt: str = "",
    seed: int = 0,
    size: int = 1024,
    model: str = "sdxl",
    strength: float = 0.6,
    steps: int = 30,
    guidance: float = 6.0,
    ip_scale: float = 0.8,
    weights: list[float] | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Draw a tileable texture. Returns float32 sRGB (size, size, 3).

    no images      text to texture
    one image      img2img variation of the photo (strength 0..1)
    several images new texture from the averaged IP-Adapter embeddings of all photos
    """
    import torch
    from diffusers import AutoPipelineForImage2Image

    from .backends._device import pick_device

    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {tuple(MODELS)}")
    images = [_square(i, size) for i in (images or [])]
    if not images and not prompt:
        raise ValueError("give a prompt or at least one image")
    device = pick_device(device)
    pipe = _load(model, device, ip_adapter=bool(images))
    gen = torch.Generator("cpu").manual_seed(seed)
    common = dict(prompt=f"{prompt}, {BASE_PROMPT}" if prompt else BASE_PROMPT, negative_prompt=NEGATIVE, num_inference_steps=steps, guidance_scale=guidance, generator=gen)

    if images:
        pipe.set_ip_adapter_scale(ip_scale)
        per_image = [
            pipe.prepare_ip_adapter_image_embeds(ip_adapter_image=[im], ip_adapter_image_embeds=None, device=device, num_images_per_prompt=1, do_classifier_free_guidance=True)
            for im in images
        ]
        common["ip_adapter_image_embeds"] = average_embeds(per_image, weights)

    if len(images) == 1:
        img2img = AutoPipelineForImage2Image.from_pipe(pipe)
        out = img2img(image=images[0], strength=strength, **common).images[0]
    else:
        out = pipe(width=size, height=size, **common).images[0]
    return np.asarray(out.convert("RGB"), dtype=np.float32) / 255.0
