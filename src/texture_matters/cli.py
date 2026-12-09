"""Command line: texture-matters photo.jpg -o out/ --backend classic --seamless --preset gltf"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .backends import BACKENDS
from .export import PRESETS, export
from .pipeline import image_to_pbr, photos_to_pbr
from .variation import vary

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="texture-matters", description="Image to PBR material maps.")
    ap.add_argument("inputs", nargs="*", help="image files or folders (optional with --gen --prompt)")
    ap.add_argument("-o", "--out", default="out", help="output folder (default: out)")
    ap.add_argument("-b", "--backend", choices=BACKENDS, default="classic")
    ap.add_argument("-p", "--preset", choices=PRESETS, default="separate")
    ap.add_argument("--seamless", action="store_true", help="make the texture tileable first")
    ap.add_argument("--blend", type=float, default=0.25, help="seamless transition width, 0-0.5 (default 0.25)")
    ap.add_argument("--tiles", action="store_true", help="input already tiles; wrap filters at the edges")
    ap.add_argument("--size", type=int, default=2048, help="max working size in px (default 2048)")
    ap.add_argument("--normal-strength", type=float, default=4.0)
    ap.add_argument("--roughness", type=float, default=None, help="fixed roughness 0-1 (overrides the estimate)")
    ap.add_argument("--metallic", type=float, default=None, help="fixed metallic 0-1 (overrides the estimate; default: backend or 0)")
    ap.add_argument("--depth-model", choices=("da3", "marigold", "v2-large", "v2-small"), default=None, help="depth/marigold backends: depth model (default da3)")
    ap.add_argument("--detail-mix", type=float, default=None, help="depth/marigold backends: luminance detail blended into height, 0 = depth only (default 0.25)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    ap.add_argument("--mix", action="store_true", help="blend ALL inputs into one material")
    ap.add_argument("--mix-scale", type=float, default=0.12, help="mix blob size as a fraction of the image (default 0.12)")
    ap.add_argument("--mix-softness", type=float, default=0.35, help="mix edge softness, low = crisp (default 0.35)")
    ap.add_argument("--mix-height-bias", type=float, default=0.6, help="how much higher relief wins in the mix (default 0.6)")
    ap.add_argument("--variations", type=int, default=0, help="also synthesize N new variations of each result")
    ap.add_argument("--seed", type=int, default=0, help="random seed for mix and variations")
    ap.add_argument("--var-size", type=int, default=None, help="variation output size in px (default: same as the source)")
    ap.add_argument("--var-patch", type=int, default=None, help="variation patch size in px (default: size/8)")
    ap.add_argument("--gen", action="store_true", help="NOVEL generation with a diffusion model (circular, so it tiles): 1 photo = new variation, several photos = new blended material, --prompt alone = text to material. Needs texture-matters[generate]")
    ap.add_argument("--prompt", default="", help="--gen: describe the material (steers or replaces the photos)")
    ap.add_argument("--gen-strength", type=float, default=0.6, help="--gen with one photo: 0 = keep the photo, 1 = ignore it (default 0.6)")
    ap.add_argument("--gen-model", choices=("sdxl", "sd15"), default="sdxl")
    ap.add_argument("--gen-size", type=int, default=1024, help="--gen: generated size in px (default 1024)")
    ap.add_argument("--gen-steps", type=int, default=30)
    ap.add_argument("--gen-ip-scale", type=float, default=0.8, help="--gen: how strongly the photos steer the result (default 0.8)")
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
    if not files and not (args.gen and args.prompt):
        print("no input images", file=sys.stderr)
        return 1

    opts = dict(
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

    def write(mat, out_dir: Path, name: str, t0: float, label: str) -> None:
        write_one(mat, out_dir, name, t0, label)
        for i in range(1, args.variations + 1):
            t1 = time.time()
            size = (args.var_size, args.var_size) if args.var_size else None
            v = vary(mat, seed=args.seed + i, size=size, patch=args.var_patch)
            write_one(v, out_dir, f"{name}_var{i}", t1, f"variation {i}")

    def write_one(mat, out_dir: Path, name: str, t0: float, label: str) -> None:
        export(mat, out_dir, name=name, preset=args.preset, preview=not args.no_preview)
        print(f"{name}: {mat.size[0]}x{mat.size[1]} {label} -> {out_dir}/ ({time.time() - t0:.1f}s)")

    if args.gen:
        from .generate import generate
        from PIL import Image

        photos = [Image.open(f) for f in files]
        # one photo: variation of it. several: with --mix one blended material; without, treated the same (blended)
        n = max(1, args.variations)
        name = (files[0].stem if len(files) == 1 else "gen") if files else "gen"
        for i in range(n):
            t0 = time.time()
            rgb = generate(
                photos, prompt=args.prompt, seed=args.seed + i, size=args.gen_size, model=args.gen_model,
                strength=args.gen_strength, steps=args.gen_steps, ip_scale=args.gen_ip_scale, device=args.device,
            )
            mat = image_to_pbr(rgb, **{**opts, "seamless": False, "already_tiles": True, "max_size": None})
            write_one(mat, Path(args.out), f"{name}_gen{i + 1}", t0, f"{args.backend} generated ({args.gen_model})")
        return 0

    if args.mix:
        t0 = time.time()
        mat = photos_to_pbr(
            files, mix_seed=args.seed, mix_scale=args.mix_scale, mix_softness=args.mix_softness, mix_height_bias=args.mix_height_bias, **opts
        )
        write(mat, Path(args.out), "mix", t0, f"{args.backend} mix of {len(files)} photos")
        return 0

    for f in files:
        t0 = time.time()
        mat = image_to_pbr(f, **opts)
        out_dir = Path(args.out) / f.stem if len(files) > 1 else Path(args.out)
        write(mat, out_dir, f.stem, t0, args.backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
