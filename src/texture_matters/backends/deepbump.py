"""DeepBump backend: the PBR stage of the original VR-Terroir ComfyUI workflow.

  albedo    = input image (pass-through; the workflow fed in already-generated textures)
  normal    = DeepBump "color to normals" (small ONNX net, tiled, overlap LARGE)
  height    = integrated from the normals (our own FFT Poisson solve)
  roughness = levels(invert(height)), the same chain as the ComfyUI graph

DeepBump is GPL-3 (https://github.com/HugoTini/DeepBump), so it isn't bundled.
We run its CLI as a separate program:

  1. download and extract a DeepBump release
  2. pip install "texture-matters[deepbump]"     # onnxruntime + imageio
  3. export TM_DEEPBUMP=/path/to/DeepBump        # folder that contains cli.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..material import from_pil, to_pil
from .marigold import height_from_normals

# Image Levels Adjustment values from the LIN workflow (0-255 scale): black, mid, white
ROUGHNESS_LEVELS = (15.6, 25.0, 175.0)


def _deepbump_dir() -> Path:
    d = os.environ.get("TM_DEEPBUMP")
    if not d or not (Path(d) / "cli.py").exists():
        raise RuntimeError(
            "DeepBump not found. Download it from https://github.com/HugoTini/DeepBump/releases, "
            "then set TM_DEEPBUMP to the folder that contains cli.py."
        )
    return Path(d)


def levels(x: np.ndarray, black: float, mid: float, white: float) -> np.ndarray:
    """Photoshop-style levels on 0-255 values: mid is the input that maps to 50% grey."""
    b, m, w = black / 255.0, mid / 255.0, white / 255.0
    t = np.clip((x - b) / max(w - b, 1e-6), 0.0, 1.0)
    pos = np.clip((m - b) / max(w - b, 1e-6), 1e-4, 1 - 1e-4)
    gamma = np.log(0.5) / np.log(pos)
    return (t**gamma).astype(np.float32)


def color_to_normals(rgb: np.ndarray, overlap: str = "LARGE") -> np.ndarray:
    root = _deepbump_dir()
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "color.png", Path(tmp) / "normals.png"
        to_pil(rgb).save(src)
        res = subprocess.run(
            [sys.executable, "cli.py", str(src), str(dst), "color_to_normals", "--color_to_normals-overlap", overlap],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not dst.exists():
            tail = "\n".join(res.stderr.strip().splitlines()[-5:])
            raise RuntimeError(f"DeepBump failed (exit {res.returncode}):\n{tail}")
        from PIL import Image

        return from_pil(Image.open(dst), size=(rgb.shape[1], rgb.shape[0]))


def estimate(rgb: np.ndarray, wrap: bool = False, device: str | None = None) -> dict[str, np.ndarray]:
    normal = color_to_normals(rgb)
    height = height_from_normals(normal, wrap)
    # The levels were tuned on DeepBump's own height output, which rarely reaches 0 or 1.
    # Ours spans the full range, so compress it first or the peaks crush to black.
    rough = levels(1.0 - (0.15 + 0.7 * height), *ROUGHNESS_LEVELS)
    return {"albedo": rgb, "normal": normal, "height": height, "roughness": rough}
