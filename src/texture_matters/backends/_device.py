from __future__ import annotations


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def wrap_pad(rgb, frac: float = 0.125):
    """Pad by wrapping so a model sees across the tile seam. Returns (padded, crop_slices)."""
    import numpy as np

    h, w = rgb.shape[:2]
    ph, pw = int(h * frac), int(w * frac)
    pad = ((ph, ph), (pw, pw)) + (((0, 0),) if rgb.ndim == 3 else ())
    return np.pad(rgb, pad, mode="wrap"), (slice(ph, ph + h), slice(pw, pw + w))
