# texture matters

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

> **Ubisoft CHORD** is currently the strongest open single-image material estimator, but its weights are research-only. Use the official [ComfyUI-Chord](https://github.com/ubisoft/ComfyUI-Chord) nodes for that. Our export presets work on its outputs too.

Speed at 1024 px on an RTX 2070 Super (8 GB): classic 4 s · deepbump 7 s · depth (DA3) 3–6 s inference, about 25–40 s end to end at 2048 px · marigold 16 s (after first model download).

### Why DA3 + a little shading

![depth models compared](examples/depth_models_compare.jpg)
*Two close-up photos. Columns: V2-small + 0.35 luminance (old default) · DA3 alone · DA3 + 0.25 · DA3 + 0.35. Each shows the height and a lit render.*

- **DA3 Mono** gets the real shapes: the driftwood is raised, the channels are cut in. It has none of V2's false blobs (dark sand read as holes) and none of V2-large's row striping.
- On close-up surfaces, every depth model smooths away the grain. A **frequency split** adds only features under about 1/128 of the image size from photo shading, so dark objects never turn into grooves.
- Camera tilt and perspective are removed with a quadratic fit. For textures, detrending in **depth** space beats `1/depth`, which leaves bright edges.
- **Marigold Depth v1.1** (tested too) is out of its depth on close-ups. In a single pass it invents a field of bumps; with an ensemble of 5 the bumps go, but so do the driftwood and the channels. It's great on scenes, not on surfaces.
- Settings carried over from depht_labs (tested on an 8 GB RTX 2070): one single pass, since tiling leaves seams; up to 2044 px; fp16 forced on pre-Ampere GPUs.

## Install

```bash
pip install -e .              # classic only
pip install -e ".[da3]"       # + Depth Anything 3 (recommended)
pip install -e ".[depth]"     # + Depth Anything V2 only
pip install -e ".[marigold]"  # + Marigold
pip install -e ".[sand3d]"    # + sand3d / Blender helper (Python 3.11 or 3.13)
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
| `-b/--backend` | `classic`, `depth`, `marigold`, `deepbump` |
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

## sand3d and Blender

[sand3d](https://github.com/Sandflow-ai/sand3d) writes 3D objects as short Python programs over Blender's `bpy`. Its materials take only flat colours, so `texture_matters.blender.apply_pbr` adds the maps:

```python
import sand3d as s3d
from texture_matters.blender import apply_pbr

bench = s3d.box("seat", 900, 320, 50)
apply_pbr(bench, "out/tidal_flat.json", tile=250)   # one repeat every 250 mm
s3d.export(bench, "bench.glb")                       # textures go into the GLB
```

![sand3d gallery](examples/sand3d_gallery.jpg)
*Four sand3d objects, each in two materials made by `classic` from the photos in `examples/photos`.*

![sand3d scene](examples/sand3d_scene.jpg)

- `apply_pbr` accepts any Blender object, a sand3d part, group or assembly handle, or a list of them. Every mesh under it gets **world-space box UVs**, so parts that touch continue one texture.
- It reads an export manifest for any preset (`name.json`, its stem, or its folder). DirectX normals (`unreal`) and the Unity mask map are converted in the shader. For GLB export, use `gltf`.
- The material carries a sand3d tag, so `s3d.export` and later sand3d verbs keep it, even under an assembly that has an `s3d.material` of its own.
- Call it once the geometry is final. sand3d edits that rebuild a mesh (`cut`, `fillet`…) drop its UVs.
- Box projection leaves a visible seam where a curved surface turns from one axis to the next (see the planter).

Full documentation, including the API, how the UVs and the sand3d tag work, and the pitfalls: [`docs/sand3d.md`](docs/sand3d.md).

`pip install -e ".[sand3d]"` needs Python 3.11 or 3.13, since `bpy` has no 3.12 wheel. The demo above is [`examples/sand3d_demo.py`](examples/sand3d_demo.py). It makes the maps, renders the gallery and the scene, and exports `scene.glb` in about a minute on CPU.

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
- [ ] sand3d: seam-free projection (baked triplanar) and AO in GLB, see [docs/sand3d.md](docs/sand3d.md#11-next-steps)

MIT licence for the code. Model weights keep their own licences (see table).
