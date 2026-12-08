"""Write a Material to disk with engine-specific naming, packing and normal conventions.

Presets:
  separate  every map as its own PNG, OpenGL normals (Blender, TouchDesigner, three.js)
  gltf      baseColor, normal (GL), ORM packed (R=AO, G=roughness, B=metallic)
  unreal    BaseColor, Normal (DirectX), ORM packed (R=AO, G=roughness, B=metallic)
  unity     BaseMap, Normal (GL), MaskMap (R=metallic, G=AO, B=detail mask, A=smoothness), HDRP style
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import ops
from .material import Material, to_pil

PRESETS = ("separate", "gltf", "unreal", "unity")


def _save(arr: np.ndarray, path: Path, bits: int = 8) -> str:
    to_pil(arr, bits).save(path)
    return path.name


def _pack(*channels: np.ndarray) -> np.ndarray:
    return np.stack(channels, -1).astype(np.float32)


def export(mat: Material, out_dir: str | Path, name: str = "material", preset: str = "separate", preview: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    p = lambda suffix: out / f"{name}_{suffix}.png"  # noqa: E731

    if preset == "separate":
        files["albedo"] = _save(mat.albedo, p("albedo"))
        files["normal"] = _save(mat.normal, p("normal_gl"))
        files["roughness"] = _save(mat.roughness, p("roughness"))
        files["metallic"] = _save(mat.metallic, p("metallic"))
        files["height"] = _save(mat.height, p("height"), bits=16)
        files["ao"] = _save(mat.ao, p("ao"))
    elif preset == "gltf":
        files["baseColor"] = _save(mat.albedo, p("baseColor"))
        files["normal"] = _save(mat.normal, p("normal"))
        files["orm"] = _save(_pack(mat.ao, mat.roughness, mat.metallic), p("orm"))
        files["height"] = _save(mat.height, p("height"), bits=16)
    elif preset == "unreal":
        files["BaseColor"] = _save(mat.albedo, p("BaseColor"))
        files["Normal"] = _save(ops.flip_green(mat.normal), p("Normal"))
        files["ORM"] = _save(_pack(mat.ao, mat.roughness, mat.metallic), p("ORM"))
        files["Height"] = _save(mat.height, p("Height"), bits=16)
    elif preset == "unity":
        files["BaseMap"] = _save(mat.albedo, p("BaseMap"))
        files["Normal"] = _save(mat.normal, p("Normal"))
        mask = _pack(mat.metallic, mat.ao, np.ones_like(mat.ao), 1.0 - mat.roughness)
        Image.fromarray((np.clip(mask, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(p("MaskMap"))
        files["MaskMap"] = p("MaskMap").name
        files["Height"] = _save(mat.height, p("Height"), bits=16)
    else:
        raise ValueError(f"unknown preset {preset!r}; choose from {PRESETS}")

    if preview:
        files["preview_sheet"] = _save(contact_sheet(mat), out / f"{name}_sheet.png")
        if mat.meta.get("seamless"):
            files["preview_tiled"] = _save(ops.tile_preview(mat.albedo, 3), out / f"{name}_tiled3x3.png")

    manifest = {"name": name, "preset": preset, "size": mat.size, "files": files, **mat.meta}
    (out / f"{name}.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def contact_sheet(mat: Material, thumb: int = 384) -> np.ndarray:
    """One row of all maps, for README images and quick checks."""
    tiles = []
    for arr in (mat.albedo, mat.normal, mat.roughness, mat.metallic, mat.height, mat.ao):
        img = to_pil(arr if arr.ndim == 3 else np.repeat(arr[..., None], 3, -1))
        img = img.resize((thumb, thumb * img.height // img.width), Image.LANCZOS)
        tiles.append(np.asarray(img, np.float32) / 255.0)
    hmin = min(t.shape[0] for t in tiles)
    return np.concatenate([t[:hmin] for t in tiles], axis=1)
