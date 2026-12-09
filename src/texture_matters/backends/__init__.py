"""Backends estimate some or all PBR maps from an RGB image.

Each backend is a callable `(rgb: np.ndarray, wrap: bool, device: str | None) -> dict[str, np.ndarray]`.
It returns any subset of: albedo, normal, roughness, metallic, height. The
pipeline fills the missing maps with the classic operations in `ops.py`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Backend = Callable[..., dict[str, np.ndarray]]


def get_backend(name: str) -> Backend:
    if name == "classic":
        from .classic import estimate
    elif name == "depth":
        from .depth import estimate
    elif name == "marigold":
        from .marigold import estimate
    elif name == "chord":
        from .chord import estimate
    elif name == "deepbump":
        from .deepbump import estimate
    else:
        raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")
    return estimate


BACKENDS = ("classic", "depth", "marigold", "deepbump", "chord")
