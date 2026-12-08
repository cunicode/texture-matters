"""Classic backend: image filters only. No GPU, no model download, MIT-clean."""

from __future__ import annotations

import numpy as np

from .. import ops


def estimate(rgb: np.ndarray, wrap: bool = False, device: str | None = None, detail: float = 0.5) -> dict[str, np.ndarray]:
    albedo = ops.delight(rgb, wrap=wrap)
    height = ops.height_from_luminance(rgb, detail=detail, wrap=wrap)
    return {
        "albedo": albedo,
        "height": height,
        "roughness": ops.roughness_from_image(rgb, wrap=wrap),
    }
