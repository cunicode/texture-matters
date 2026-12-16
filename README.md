# texture matters

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cunicode/texture-matters/blob/claude/bold-noether-pdykd0/notebooks/texture_matters_colab.ipynb)

**Photo in, PBR material out.** Turn any surface photo into albedo, normal, roughness, metallic, height and AO maps. You can make it tileable and export it for glTF / three.js, Unreal, Unity or Blender.

```bash
texture-matters photo.jpg --seamless --preset gltf -o out/
```

![backends compared](examples/backends_compare.jpg)
*Rows: classic, depth, deepbump, marigold. Columns: albedo, normal, roughness, metallic, height, AO. Input: a tidal-flat photo, `--seamless`, 1024 px.*

## Backends

| backend | what it does | needs | licence of weights |
|---|---|---|---|
| `classic` (default) | image filters: de-light, multi-scale height, normals, cavity AO, heuristic roughness | CPU only, no downloads | n/a (MIT) |
| `depth` | **Depth Anything 3 Mono** for large and medium forms (single pass, up to 2044 px) + micro relief from shading (frequency split, `--detail-mix`) | `pip install "texture-matters[da3]"` (falls back to V2 via `[depth]`), CUDA GPU recommended | Apache-2.0 |
| `deepbump` | the PBR stage of our original ComfyUI workflow: DeepBump colour→normals, height integrated from normals, roughness = levels(invert(height)); albedo passed through | [DeepBump](https://github.com/HugoTini/DeepBump) installed separately + `TM_DEEPBUMP=/path`, `pip install "texture-matters[deepbump]"` | GPL-3 (run as a separate program, not bundled) |
| `marigold` | learned de-lit albedo, roughness and metallic (Marigold IID-Appearance v1.1); height/normals from the `depth` pipeline | `pip install "texture-matters[marigold,da3]"`, CUDA GPU (≥4 GB free; offloads automatically below 6 GB) | CreativeML Open RAIL++-M |

Maps a backend doesn't predict fall back to the classic estimate.

> **Ubisoft CHORD** is currently the strongest open single-image material estimator, but its code and weights are research-only. The `chord` backend runs the official [CHORD repo](https://github.com/ubisoft/ubisoft-laforge-chord) as a separate program: clone it, install its requirements, accept the model terms on Hugging Face and `huggingface-cli login`, then `export TM_CHORD=/path/to/ubisoft-laforge-chord` (optionally `TM_CHORD_PYTHON` for its venv). Needs a CUDA GPU.

Speed at 1024 px on an RTX 2070 Super (8 GB): classic 4 s · deepbump 7 s · depth (DA3) 3–6 s inference, about 25–40 s end to end at 2048 px · marigold 16 s (after first model download).

### Why DA3 + a little shading

![depth models compared](examples/depth_models_compare.jpg)
*Two close-up photos. Columns: V2-small + 0.35 luminance (old default) · DA3 alone · DA3 + 0.25 · DA3 + 0.35. Each shows the height and a lit render.*

- **DA3 Mono** gets the real shapes: the driftwood is raised, the channels are cut in. It has none of V2's false blobs (dark sand read as holes) and none of V2-large's row striping.
- On close-up surfaces, every depth model smooths away the grain. A **frequency split** adds only features under about 1/128 of the image size from photo shading, so dark objects never turn into grooves.
- Camera tilt and perspective are removed with a quadratic fit. For textures, detrending in **depth** space beats `1/depth`, which leaves bright edges.
- **Marigold Depth v1.1** (tested too) is out of its depth on close-ups. In a single pass it invents a field of bumps; with an ensemble of 5 the bumps go, but so do the driftwood and the channels. It's great on scenes, not on surfaces.
- Settings carried over from depht_labs (tested on an 8 GB RTX 2070): one single pass, since tiling leaves seams; up to 2044 px; fp16 forced on pre-Ampere GPUs.

## Three goals

1. **Photo to PBR:** `texture-matters photo.jpg -b classic` (see backends above).
2. **Photo to a NEW variation:** `texture-matters photo.jpg --variations 4 --seed 1` synthesizes new layouts of the same material (patch-based quilting with min-cut seams, applied jointly to every map; CPU only). Use `--var-size 2048` for a bigger output and `--var-patch` for larger structures (bigger patch = more of the original layout kept; raise it if you see block edges).
3. **Several photos to one blended material:** `texture-matters soil.jpg stone.jpg moss.jpg --mix --seamless` makes a PBR set for each photo, then blends them with organic, height-aware masks (relief pokes through, normals are blended as vectors). Tune with `--mix-scale` (blob size), `--mix-softness` (crisp vs soft edges), `--mix-height-bias`, and `--seed` for a different arrangement. Combine with `--variations N`.

### Novel generation (`--gen`): tiling and new materials drawn by a model, not blended pixels

`pip install -e ".[generate]"`, CUDA GPU (about 10 GB for SDXL at 1024; low VRAM offloads). Uses SDXL (Open RAIL++-M) with circular padding on every conv, so what it draws tiles, plus IP-Adapter (Apache-2.0) to condition on photos.

```bash
texture-matters rock.jpg --gen -b chord                                # new tileable variation of the photo
texture-matters rock.jpg --gen --gen-strength 0.85 --variations 4      # drifts further: new rock, same family
texture-matters soil.jpg stone.jpg moss.jpg --gen --prompt "mossy ground"   # NEW material from all three
texture-matters --gen --prompt "wet slate tiles, cracked" -b marigold  # text to material
```
Flow: model draws a tileable sRGB image, then the chosen backend (`chord`, `marigold`, ...) estimates the PBR maps from it. `--gen-strength` (one photo: 0 keeps it, 1 ignores it), `--gen-ip-scale` (how strongly photos steer), `--seed`, `--gen-size`, `--gen-steps`, `--gen-model sdxl|sd15`.

The multi-photo mix averages the photos' IP-Adapter embeddings, so the model invents a texture with their combined character instead of cross-fading them. `--gen` replaces the CPU `--variations` quilting and `--mix` blending above.

Python: `photos_to_pbr([...])`, `mix([...materials])`, `vary(material, seed=1)`.

## Install

```bash
pip install -e .              # classic only
pip install -e ".[da3]"       # + Depth Anything 3 (recommended)
pip install -e ".[depth]"     # + Depth Anything V2 only
pip install -e ".[marigold]"  # + Marigold
```

## Usage

```bash
texture-matters photo.jpg                          # separate PNGs in ./out
texture-matters photos/ -b depth --seamless        # batch a folder, tileable
texture-matters bark.jpg -b marigold -p unreal     # Unreal: DX normal + ORM
texture-matters tile.png --tiles --roughness 0.6   # input already tiles; fixed roughness
```

| flag | meaning |
|---|---|
| `-b/--backend` | `classic`, `depth`, `marigold`, `deepbump`, `chord` |
| `-p/--preset` | `separate`, `gltf`, `unreal`, `unity` |
| `--seamless` | make the texture tileable before estimating (all maps then tile) |
| `--blend` | width of the seamless transition, 0–0.5 |
| `--tiles` | the input already tiles: keep it and wrap filters across edges |
| `--size` | max working resolution (default 2048) |
| `--normal-strength` | normal intensity when normals come from height |
| `--roughness`, `--metallic` | fixed values |
| `--depth-model` | `da3` (default), `marigold`, `v2-large`, `v2-small` |
| `--detail-mix` | 0–1, micro relief from shading added to depth (default 0.25; 0 = geometry from depth only) |

```python
from texture_matters import image_to_pbr
from texture_matters.export import export

mat = image_to_pbr("photo.jpg", backend="depth", seamless=True)
export(mat, "out/", name="soil", preset="gltf")
```

## ComfyUI

[`comfyui/pbr_deepbump.json`](comfyui/pbr_deepbump.json) is the original node graph (DeepBump (mtb) + levels + seamless checker). The `deepbump` backend reproduces it without ComfyUI.

## Export presets

| preset | files | normal |
|---|---|---|
| `separate` | albedo, normal_gl, roughness, metallic, height (16-bit), ao | OpenGL (Y+) |
| `gltf` | baseColor, normal, **ORM** (R=AO, G=roughness, B=metallic), height | OpenGL |
| `unreal` | BaseColor, Normal, **ORM**, Height | **DirectX (Y−)** |
| `unity` | BaseMap, Normal, **MaskMap** (R=metallic, G=AO, B=detail, A=smoothness), Height | OpenGL |

Every export also writes a `_sheet.png` contact sheet, a `_tiled3x3.png` seam check (when seamless) and a JSON manifest.

## Limits

- Marigold sometimes reads wet or glossy surfaces as metal. Pass `--metallic 0` for non-metals.

- One photo can't fully separate colour from lighting. `classic` removes soft gradients only. Hard shadows and highlights stay in the albedo, and `marigold` does much better there.
- Height from a photo is relative, so tune `--normal-strength` per material.
- `--seamless` cross-fades with a half-offset copy. It's great on stochastic surfaces (soil, stone, bark, plaster) but shows ghosting on regular patterns (bricks, tiles).

## Roadmap

- [ ] browser version: Transformers.js + WebGPU as in [fogyou](https://github.com/cunicode/fogyou) (Depth Anything V2 Small/Base); try a DA3 Small ONNX export, plus the classic ops in shaders
- [ ] TouchDesigner `.tox` for live camera → PBR
- [ ] ComfyUI nodes wrapping this package
- [ ] better seamless (patch-based / diffusion inpainting of seams)

MIT licence for the code. Model weights keep their own licences (see table).
