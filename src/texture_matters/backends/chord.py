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

The model runs at 1024x1024 internally and needs a CUDA GPU.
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


def run_chord(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Run CHORD's test.py on one image and load its output maps."""
    root = _chord_dir()
    python = os.environ.get("TM_CHORD_PYTHON", sys.executable)
    h, w = rgb.shape[:2]
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = Path(tmp) / "in", Path(tmp) / "out"
        indir.mkdir()
        to_pil(rgb).save(indir / "tm.png")
        res = subprocess.run(
            [python, "test.py", "--input-dir", str(indir), "--output-dir", str(outdir)],
            cwd=root,
            capture_output=True,
            text=True,
        )
        maps_dir = outdir / "tm"
        if res.returncode != 0 or not maps_dir.exists():
            tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-5:])
            raise RuntimeError(
                f"CHORD failed (exit {res.returncode}). Did you accept the model terms and run "
                f"`huggingface-cli login`?\n{tail}"
            )

        def read(name: str, gray: bool) -> np.ndarray | None:
            p = maps_dir / f"{name}.png"
            return from_pil(Image.open(p), size=(w, h), gray=gray) if p.exists() else None

        return {
            "albedo": read("basecolor", False),
            "normal": read("normal", False),
            "roughness": read("roughness", True),
            "metallic": read("metalness", True),
        }


def estimate(rgb: np.ndarray, wrap: bool = False, device: str | None = None) -> dict[str, np.ndarray]:
    src, crop = wrap_pad(rgb) if wrap else (rgb, (slice(None), slice(None)))
    raw = run_chord(src)
    maps = {k: v[crop] for k, v in raw.items() if v is not None}
    if "normal" in maps:
        maps["height"] = height_from_normals(maps["normal"], wrap)
    return maps
