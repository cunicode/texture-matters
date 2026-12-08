"""Material container and image helpers.

Conventions inside the library:
- every map is a float32 numpy array in [0, 1]
- albedo is RGB (H, W, 3) in sRGB
- normal is RGB (H, W, 3), OpenGL convention (Y+ / green up), encoded 0.5 + 0.5 * n
- roughness, metallic, height, ao are single channel (H, W)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

MAP_NAMES = ("albedo", "normal", "roughness", "metallic", "height", "ao")


@dataclass
class Material:
    albedo: np.ndarray
    normal: np.ndarray
    roughness: np.ndarray
    metallic: np.ndarray
    height: np.ndarray
    ao: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.albedo.shape[:2]
        return w, h

    def maps(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in MAP_NAMES}


def load_image(path: str | Path, max_size: int | None = None) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1]. Optionally fit the longest side to max_size."""
    img = Image.open(path).convert("RGB")
    if max_size and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def to_pil(arr: np.ndarray, bits: int = 8) -> Image.Image:
    a = np.clip(arr, 0.0, 1.0)
    if bits == 16 and a.ndim == 2:
        return Image.fromarray((a * 65535.0 + 0.5).astype(np.uint16))
    return Image.fromarray((a * 255.0 + 0.5).astype(np.uint8))


def from_pil(img: Image.Image, size: tuple[int, int] | None = None, gray: bool = False) -> np.ndarray:
    img = img.convert("L" if gray else "RGB")
    if size and img.size != size:
        img = img.resize(size, Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def normalize(x: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(x, [lo_pct, hi_pct])
    if hi - lo < 1e-8:
        return np.full_like(x, 0.5)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
