"""Command line: texture-matters photo.jpg -o out/ --backend classic --seamless --preset gltf"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .backends import BACKENDS
from .export import PRESETS, export
from .pipeline import image_to_pbr

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def _ranged(lo: float, hi: float | None = None, kind: type = float):
    """argparse type: a number in [lo, hi] (no upper bound when hi is None)."""

    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a valid {kind.__name__}") from None
        if value < lo or (hi is not None and value > hi):
            bound = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
            raise argparse.ArgumentTypeError(f"{value} is out of range; must be {bound}")
        return value

    return parse


def _unique_names(files: list[Path]) -> list[tuple[Path, str]]:
    """Drop repeated inputs and give every file its own output name.

    Files with the same stem (a/rock.jpg, b/rock.png) would overwrite each
    other, so later ones get a suffix: rock, rock_2, rock_3.
    """
    seen_paths: set[Path] = set()
    used: set[str] = set()
    out: list[tuple[Path, str]] = []
    for f in files:
        key = f.resolve()
        if key in seen_paths:
            continue
        seen_paths.add(key)
        name, n = f.stem, 1
        while name in used:
            n += 1
            name = f"{f.stem}_{n}"
        if name != f.stem:
            print(f"note: {f} is saved as {name!r} (name already used)", file=sys.stderr)
        used.add(name)
        out.append((f, name))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="texture-matters", description="Image to PBR material maps.")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("-o", "--out", default="out", help="output folder (default: out)")
    ap.add_argument("-b", "--backend", choices=BACKENDS, default="classic")
    ap.add_argument("-p", "--preset", choices=PRESETS, default="separate")
    ap.add_argument("--seamless", action="store_true", help="make the texture tileable first")
    ap.add_argument("--blend", type=_ranged(0.0, 0.5), default=0.25, help="seamless transition width, 0-0.5 (default 0.25)")
    ap.add_argument("--tiles", action="store_true", help="input already tiles; wrap filters at the edges")
    ap.add_argument("--size", type=_ranged(16, kind=int), default=2048, help="max working size in px (default 2048)")
    ap.add_argument("--normal-strength", type=_ranged(0.0), default=4.0)
    ap.add_argument("--roughness", type=_ranged(0.0, 1.0), default=None, help="fixed roughness 0-1 (overrides the estimate)")
    ap.add_argument("--metallic", type=_ranged(0.0, 1.0), default=None, help="fixed metallic 0-1 (overrides the estimate; default: backend or 0)")
    ap.add_argument("--depth-model", choices=("da3", "marigold", "v2-large", "v2-small"), default=None, help="depth/marigold backends: depth model (default da3)")
    ap.add_argument("--detail-mix", type=_ranged(0.0, 1.0), default=None, help="depth/marigold backends: luminance detail blended into height, 0 = depth only (default 0.25)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args(argv)

    files: list[Path] = []
    for item in args.inputs:
        path = Path(item)
        if path.is_dir():
            files += sorted(f for f in path.iterdir() if f.suffix.lower() in IMAGE_EXT)
        elif path.exists():
            files.append(path)
        else:
            print(f"skip: {item} not found", file=sys.stderr)
    if not files:
        print("no input images", file=sys.stderr)
        return 1

    jobs = _unique_names(files)
    for f, name in jobs:
        t0 = time.time()
        mat = image_to_pbr(
            f,
            backend=args.backend,
            seamless=args.seamless,
            seamless_blend=args.blend,
            already_tiles=args.tiles,
            max_size=args.size,
            normal_strength=args.normal_strength,
            roughness=args.roughness,
            metallic=args.metallic,
            device=args.device,
            depth_model=args.depth_model,
            detail_mix=args.detail_mix,
        )
        out_dir = Path(args.out) / name if len(jobs) > 1 else Path(args.out)
        export(mat, out_dir, name=name, preset=args.preset, preview=not args.no_preview)
        print(f"{f.name}: {mat.size[0]}x{mat.size[1]} {args.backend} -> {out_dir}/ ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
