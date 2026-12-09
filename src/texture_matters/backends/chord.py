"""Ubisoft CHORD backend: SVBRDF estimation (albedo, normal, roughness, metallic).

  albedo, normal, roughness, metallic = CHORD (SIGGRAPH Asia 2025)
  height                              = integrated from the normals (our FFT Poisson solve)

CHORD's weights and code are under the Ubisoft Machine Learning License
(research-only, copyleft), so nothing is bundled. We run its own CLI
(test.py) as a separate program:

  1. git clone https://github.com/ubisoft/ubisoft-laforge-chord
  2. install its requirements (torch, requirements.txt) in any Python environment
  3. accept the model terms at https://huggingface.co/Ubisoft/ubisoft-laforge-chord
     and run `huggingface-cli login`
  4. export TM_CHORD=/path/to/ubisoft-laforge-chord
     export TM_CHORD_PYTHON=/path/to/its/venv/bin/python   # optional, default: this Python

The model runs at 1024x1024, so larger images (e.g. 2K) are processed as overlapping
1024 px tiles and blended. Needs a CUDA GPU.
Assumes CHORD's normal map is OpenGL (Y+), like the rest of the library.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..material import from_pil, to_pil
from ._device import wrap_pad
from .marigold import height_from_normals


def _chord_dir() -> Path:
    d = os.environ.get("TM_CHORD")
    if not d or not (Path(d) / "test.py").exists():
        raise RuntimeError(
            "CHORD not found. Clone https://github.com/ubisoft/ubisoft-laforge-chord, "
            "then set TM_CHORD to the folder that contains test.py."
        )
    return Path(d)


TILE = 1024      # CHORD's native resolution
OVERLAP = 128    # feathered blend width between tiles


def tile_starts(length: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    """Start offsets that cover `length` with tiles of `tile` px overlapping by at least `overlap`."""
    if length <= tile:
        return [0]
    n = -(-(length - overlap) // (tile - overlap))  # ceil
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def _window(h: int, w: int, overlap: int = OVERLAP) -> np.ndarray:
    def ramp(n: int) -> np.ndarray:
        r = np.ones(n, np.float32)
        k = min(overlap, n // 2)
        if k:
            edge = (np.sin(0.5 * np.pi * (np.arange(k) + 0.5) / k) ** 2).astype(np.float32)
            r[:k] = np.minimum(r[:k], edge)
            r[n - k :] = np.minimum(r[n - k :], edge[::-1])
        return np.maximum(r, 1e-3)

    return ramp(h)[:, None] * ramp(w)[None, :]


def run_chord(rgb: np.ndarray, tile: int = TILE) -> dict[str, np.ndarray]:
    """Run CHORD's test.py on an image and load its output maps.

    Images larger than `tile` px are processed as overlapping tiles in a single
    CHORD run (the model loads once) and blended with a feathered window, so a 2K
    photo keeps CHORD's native 1024 px detail instead of being downscaled.
    """
    root = _chord_dir()
    python = os.environ.get("TM_CHORD_PYTHON", sys.executable)
    h, w = rgb.shape[:2]
    ys, xs = tile_starts(h, tile), tile_starts(w, tile)
    boxes = [(y, x, min(tile, h - y), min(tile, w - x)) for y in ys for x in xs]
    names = {"albedo": ("basecolor", False), "normal": ("normal", False), "roughness": ("roughness", True), "metallic": ("metalness", True)}
    acc: dict[str, np.ndarray] = {}
    wsum = np.zeros((h, w), np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = Path(tmp) / "in", Path(tmp) / "out"
        indir.mkdir()
        for i, (y, x, th, tw) in enumerate(boxes):
            to_pil(rgb[y : y + th, x : x + tw]).save(indir / f"t{i:04d}.png")
        res = subprocess.run(
            [python, "test.py", "--input-dir", str(indir), "--output-dir", str(outdir)],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not (outdir / f"t{len(boxes) - 1:04d}").exists():
            tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-5:])
            raise RuntimeError(
                f"CHORD failed (exit {res.returncode}). Did you accept the model terms and run "
                f"`huggingface-cli login`?\n{tail}"
            )
        for i, (y, x, th, tw) in enumerate(boxes):
            win = _window(th, tw) if len(boxes) > 1 else np.ones((th, tw), np.float32)
            wsum[y : y + th, x : x + tw] += win
            for key, (fname, gray) in names.items():
                p = outdir / f"t{i:04d}" / f"{fname}.png"
                if not p.exists():
                    continue
                m = from_pil(Image.open(p), size=(tw, th), gray=gray)
                buf = acc.setdefault(key, np.zeros((h, w) + m.shape[2:], np.float32))
                buf[y : y + th, x : x + tw] += m * (win if gray else win[..., None])
    out = {k: v / (wsum if v.ndim == 2 else wsum[..., None]) for k, v in acc.items()}
    if "normal" in out and len(boxes) > 1:  # blending shortens vectors; restore unit length
        n = out["normal"] * 2 - 1
        out["normal"] = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6) * 0.5 + 0.5).astype(np.float32)
    return out


def estimate(rgb: np.ndarray, wrap: bool = False, device: str | None = None) -> dict[str, np.ndarray]:
    src, crop = wrap_pad(rgb) if wrap else (rgb, (slice(None), slice(None)))
    raw = run_chord(src)
    maps = {k: v[crop] for k, v in raw.items()}
    if "normal" in maps:
        maps["height"] = height_from_normals(maps["normal"], wrap)
    return maps
