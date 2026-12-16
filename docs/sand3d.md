# texture-matters × sand3d: PBR materials on code-built 3D objects

`texture_matters.blender` puts the maps texture-matters makes onto Blender objects, sand3d parts included. This page covers what sand3d is, how the helper works, its full API, the demo, the tests, and the pitfalls found while building it.

![gallery](../examples/sand3d_gallery.jpg)

## Contents

1. [What sand3d is](#1-what-sand3d-is)
2. [Why the two fit together](#2-why-the-two-fit-together)
3. [Install](#3-install)
4. [Quick start](#4-quick-start)
5. [API reference](#5-api-reference)
6. [How it works](#6-how-it-works)
7. [The demo](#7-the-demo)
8. [Tests](#8-tests)
9. [Pitfalls and fixes](#9-pitfalls-and-fixes)
10. [Limits](#10-limits)
11. [Next steps](#11-next-steps)

---

## 1. What sand3d is

[sand3d](https://github.com/Sandflow-ai/sand3d) (Sandflow, Apache-2.0, tested at **v1.7.0**) is a Python library for writing 3D objects as short programs (profiles, solids, edits, joints, assemblies) over Blender's `bpy`. It is designed so a language model can write those programs in a few hundred tokens and a person can still read them.

| | |
|---|---|
| Website | <https://sandflow.ai/sand3d/> |
| Code | <https://github.com/Sandflow-ai/sand3d> |
| Docs | <https://sand3d.sandflow.ai/> |
| Datasets | 100K objects as code, plus 10K organic assets, CC BY 4.0, on Hugging Face (`Sandflow/sand3d` collection) |
| Model | Dust 9B, open weights, writes sand3d programs (released 15 Dec 2026) |
| Runtime | `pip install sand3d` pulls `bpy` (Blender as a Python module): 5.2 LTS on Python 3.13, 4.5 LTS on Python 3.11 |
| Units | millimetres by default (`s3d.units("cm" \| "m")` changes it); `export` writes metres |
| Export | GLB, URDF, USDA, IFC, OBJ, STL |

```python
import sand3d as s3d

def bracket(w=80, d=40, t=6):
    plate = s3d.extrude("plate", s3d.rect(w, d, r=4), t)
    s3d.hole(plate, 6.6, on=s3d.grid(2, 1, 50, 0))
    s3d.fillet(plate, 1, edges="top")
    return plate

s3d.export(bracket(), "bracket.glb")
```

## 2. Why the two fit together

`s3d.material(part, kind, color=..., roughness=..., ...)` gives each part one Principled BSDF of **flat values**: a preset (`oak`, `concrete`, `sand`, `rock`, …) plus colour, roughness and metallic overrides, or a per-face colour function. There are no image textures. Even the natural presets say so: *"flat average colours, no texture"*.

texture-matters produces exactly what is missing: tileable base colour, normal, roughness/metallic (ORM) and height maps from a photo. `apply_pbr` connects the two.

## 3. Install

```bash
pip install -e ".[sand3d]"      # texture-matters + sand3d (+ bpy)
```

- **Python 3.11 or 3.13 only.** `bpy` has no wheel for 3.12, nor for Intel Macs from 5.2 on (use 3.11 there).
- The `bpy` wheel is large (several hundred MB) and needs no separate Blender install.
- The helper works without sand3d too, inside Blender's own Python or with plain `bpy`.
- `load_maps` is pure Python and needs no Blender at all.

With `uv`:

```bash
uv venv -p 3.13 .venv && uv pip install -e ".[sand3d,dev]"
```

## 4. Quick start

```bash
texture-matters photo.jpg --seamless --preset gltf -o out/     # writes out/photo.json + maps
```

```python
import sand3d as s3d
from texture_matters.blender import apply_pbr

bench = s3d.box("seat", 900, 320, 50)
apply_pbr(bench, "out/photo.json", tile=250)   # one texture repeat every 250 mm
s3d.export(bench, "bench.glb")                 # base colour, ORM and normal inside the GLB
```

Several materials on one assembly: call it once per part or sub-assembly. The last call on a mesh wins.

```python
scene = s3d.assembly("scene", slab, bench, planter)
apply_pbr(scene, "out/tidal_flat.json", tile=250)        # everything
apply_pbr(slab, "out/mudflat.json", tile=500)            # then the slab differently
s3d.export(scene, "scene.glb")
```

Plain Blender works the same way:

```python
import bpy
from texture_matters.blender import apply_pbr
apply_pbr(bpy.context.selected_objects, "out/bark", tile=0.5)   # metres in a default scene
```

## 5. API reference

All four live in `texture_matters.blender`.

### `apply_pbr(target, source, *, tile=None, normal_strength=1.0, bump=0.0, name=None) -> bpy.types.Material`

Gives every mesh under `target` box UVs and the manifest's material, and returns the material.

| argument | meaning |
|---|---|
| `target` | a `bpy.types.Object`, a sand3d handle (anything with `.root`, as `s3d.assembly` returns), or a list or tuple of these, nested as deep as you like. Every **mesh** in each tree (the object and `children_recursive`) is affected; empties, lights and cameras are skipped. |
| `source` | an export manifest: `out/name.json`, its stem `out/name`, or a folder holding exactly one manifest |
| `tile` | scene units per texture repeat (millimetres in a default sand3d program). `None` fits one repeat across the largest side of the target's world bounding box. Must be > 0. |
| `normal_strength` | Normal Map node strength |
| `bump` | > 0 adds the height map as a Bump node on top of the normal map (strength clamped to 1). It affects renders only; glTF has no slot for it. |
| `name` | material name; defaults to `tm_<manifest name>` |

Raises `ValueError` if there are no meshes under `target` or `tile <= 0`, and `FileNotFoundError` if the manifest or a map it lists is missing.

Side effects on each mesh:
- creates or overwrites a UV layer named `TM_UV`, made active and active for render
- replaces all its material slots with the one material and zeroes `material_index`
- sets the custom property `s3d_material` (see [§6.3](#63-surviving-sand3d))

### `pbr_material(source, *, name=None, normal_strength=1.0, bump=0.0) -> bpy.types.Material`

Builds (or reuses) the material alone, without touching any object. A material is reused when the manifest's absolute path, `normal_strength` and `bump` all match. The match is keyed in the custom property `texture_matters`. Images load with `check_existing=True`, so each file is loaded once.

### `box_uv(ob, tile, uv_name="TM_UV") -> None`

World-space box projection on one mesh object (see [§6.2](#62-box-uvs)). It runs entirely through `foreach_get`/`foreach_set` with NumPy: no operators, no edit mode and no context needed. That makes it safe in background scripts.

### `load_maps(source) -> dict`

Reads a manifest without Blender.

```python
{"name": "sand", "preset": "gltf", "dir": Path("out"), "manifest": Path("out/sand.json"),
 "files": {"baseColor": Path("out/sand_baseColor.png"), "normal": ..., "orm": ..., "height": ...}}
```

Preview files (`preview_sheet`, `preview_tiled`) are left out. Raises `FileNotFoundError` for a missing manifest or map, or when a folder holds zero or several manifests. Raises `ValueError` for an unknown preset.

## 6. How it works

### 6.1 Material graph per preset

One Principled BSDF. Every image reads the `TM_UV` layer through a UV Map node. Base colour is sRGB; every other map is loaded as Non-Color.

| preset | base colour | roughness | metallic | normal |
|---|---|---|---|---|
| `separate` | `albedo` | `roughness` (grey) | `metallic` (grey) | `normal` (GL) |
| `gltf` | `baseColor` | `orm` → G | `orm` → B | `normal` (GL) |
| `unreal` | `BaseColor` | `ORM` → G | `ORM` → B | `Normal` (DX): green flipped back to GL (1 − G) |
| `unity` | `BaseMap` | 1 − `MaskMap` alpha (smoothness) | `MaskMap` → R | `Normal` (GL) |

AO is not wired into the shader: path tracing makes its own occlusion. With `bump > 0`, the height map goes through a Bump node whose Normal input is the normal-map result.

**For GLB, use the `gltf` preset.** Blender's glTF exporter recognises image → Separate Color → Roughness/Metallic and image → Normal Map, so the GLB gets `baseColorTexture`, `metallicRoughnessTexture` and `normalTexture`. The Math nodes the `unreal` and `unity` graphs need can't be expressed in glTF, so those graphs are for rendering inside Blender.

### 6.2 Box UVs

For every face:
1. Take the face normal in world space. Normals transform by the inverse transpose, so non-uniform scale (the demo's squashed sphere) stays correct.
2. Pick the axis it points along most: `argmax(|n|)`.
3. Project the face's world-space corner positions on the other two axes and divide by `tile`.

| dominant axis | u | v |
|---|---|---|
| X | `y · sign(nx)` | `z` |
| Y | `−x · sign(ny)` | `z` |
| Z | `x` | `y · sign(nz)` |

The sign terms keep the image unmirrored when seen from outside. Because the projection uses **world** coordinates, separate parts that touch (a bench seat and its legs) continue the same texture, and a texture's scale is physical: `tile=250` means 250 mm everywhere. glTF viewers rebuild tangents from these UVs (MikkTSpace), so the normal maps light correctly.

The UVs are baked at the current pose. A part moved afterwards carries its UVs with it, so its texture no longer lines up with its neighbours. Call `apply_pbr` again after moving parts if that matters.

### 6.3 Surviving sand3d

sand3d re-resolves materials **after every public verb** and inside `export` (`sand3d.materials.resolve`). Every mesh is given the material of its nearest ancestor-or-self that carries the custom property `s3d_material`. A hand-made material on a part under an `s3d.material(...)` assembly is replaced. Without the fix below, an `apply_pbr` part under an `oak` assembly was exported as `oak`.

`resolve` looks the tag up in `{m["s3d_material"]: m for m in bpy.data.materials}` before making a new material. So `pbr_material` stores a unique tag on the material:

```json
{"kind": "plastic", "texture_matters": "<manifest path + settings>"}
```

and `apply_pbr` writes the same string to each mesh object. The mesh is then its own nearest tagged ancestor, and its tag resolves to our material. That holds through later verbs and through `s3d.export`. `"kind": "plastic"` is only there so sand3d's `look()` parses the tag.

This relies on sand3d internals: the `s3d_material` property name and how `resolve` caches materials. It is pinned by `test_apply_pbr_survives_sand3d_export`, so a sand3d update that changes either fails that test.

## 7. The demo

`examples/sand3d_demo.py` runs the whole chain:

1. **Photos → maps.** `image_to_pbr(photo, backend, seamless=True)` and then `export(..., preset="gltf")` for each photo, written to `<out>/maps/`.
2. **Objects.** Four sand3d programs written in the script, in millimetres:
   - `planter`: a revolved tapered pot
   - `bench`: a filleted seat on two slab legs, as an assembly
   - `stele`: a slab with an arched window cut through (a cylinder plus a box)
   - `boulder`: a sphere scaled `(1, 0.75, 0.55)`

   They are laid out in a row, 250 mm apart.
3. **Gallery.** Every object in every material, one object visible at a time, framed with `camera_fit_coords` and rendered, then pasted into a labelled contact sheet (`gallery.jpg`).
4. **Scene.** A filleted 60 mm slab under all of them. The objects wear the first material at `tile`, the slab the last material at `2 × tile`. The scene is rendered (`scene.png`) and exported with `s3d.export` (`scene.glb`, textures embedded).

```bash
python examples/sand3d_demo.py --out out/sand3d_demo
```

| flag | default | meaning |
|---|---|---|
| `--photos` | `examples/photos/tidal_flat.jpg examples/photos/mudflat.jpg` | one material per photo; one gallery row each |
| `--out` | `out/sand3d_demo` | output folder (`out/` is git-ignored) |
| `--backend` | `classic` | any texture-matters backend (`depth`, `marigold` need a GPU) |
| `--tile` | `250` | millimetres per texture repeat |
| `--samples` | `32` | Cycles samples, denoised |
| `--size` | `480` | gallery cell size in pixels; the scene is 3 × that wide, 16:9 |

Output:

```
out/sand3d_demo/
├─ maps/            tidal_flat_*.png, mudflat_*.png, *.json, contact sheets
├─ renders/         one PNG per object × material
├─ gallery.jpg
├─ scene.png
└─ scene.glb
```

Rendering is Cycles on CPU with AgX, one sun (3° soft, 4 W/m²), a grey sky and a grey floor plane that is not exported. The full run takes about 75 s on the cloud container used here: 8 gallery renders at 480 px and one 1440 × 810 scene.

The README images `examples/sand3d_gallery.jpg` and `examples/sand3d_scene.jpg` come from this script at its defaults. The photos in `examples/photos/` are the raw input tiles cropped from `examples/depth_models_compare.jpg`: `tidal_flat.jpg` is 296 px and `mudflat.jpg` is 316 px. They are small, so the texture repeats visibly; use larger photos for real work.

![scene](../examples/sand3d_scene.jpg)

## 8. Tests

`tests/test_blender.py`:

| test | needs | checks |
|---|---|---|
| `test_load_maps_every_preset` (×4) | nothing | all three source spellings resolve for every preset; preview files left out |
| `test_load_maps_missing_file` | nothing | a deleted map raises `FileNotFoundError` |
| `test_apply_pbr_survives_sand3d_export` | `sand3d` (skipped otherwise) | the material holds under an `oak` assembly after a later verb; `TM_UV` is active; a 100 mm box at `tile=50` spans exactly 2 UV units; the GLB carries `baseColorTexture` and `normalTexture` for our material, and `oak` for the rest |

```bash
pytest -q tests      # 13 passed with sand3d installed (Python 3.13, bpy 5.2.6)
```

Without sand3d the Blender test is skipped and the rest run anywhere.

## 9. Pitfalls and fixes

Problems hit while building this, in case you script Blender around sand3d yourself:

| symptom | cause | fix |
|---|---|---|
| Hand-made material replaced by the assembly's preset in the GLB | sand3d re-resolves materials after every verb and on export | shared tag on mesh and material ([§6.3](#63-surviving-sand3d)) |
| Texture looks like a flat average colour | UVs in object units with a projection size of 1: a 1400 mm slab tiled 1400 times | scale UVs by a physical `tile` |
| All-grey render | camera `clip_end` defaults to 100 units, and a sand3d scene is in millimetres | set clip distances from the framed size |
| Slab renders black | its top face coincided with the floor plane at z = 0 | put the slab on the floor and lift the objects with `s3d.transform(r, z=t)` |
| Framing drifts, worse on the first object | `matrix_world` is stale after `s3d.at` / `s3d.transform` until the view layer updates | `bpy.context.view_layer.update()` before reading transforms |
| Off-centre after adding a margin | scaling the camera position about the box centre, which is not on the view axis | pull back along the camera's own +Z |
| `Draco` / `MeshOptimizer` errors in the log | the `bpy` wheel ships without those libraries | harmless unless you ask the glTF exporter for compression |
| `DeprecationWarning: use_nodes` | Blender 5.x deprecates it for 6.0 | harmless for now |

## 10. Limits

- **Box-projection seams.** On curved surfaces (the planter's wall, the boulder) you can see a line where the dominant axis changes. Stochastic textures hide it better than structured ones.
- **Call it last.** sand3d edits that rebuild a mesh (`cut`, `fillet`, `hole`, …) create a new mesh without our UV layer. Apply materials once the geometry is final.
- **Pose-baked UVs.** Joints moved after `apply_pbr` slide their part's texture relative to its neighbours.
- **No AO or height in the GLB.** glTF's `occlusionTexture` is not wired, and displacement has no glTF slot. `bump` is render-only.
- **One material per call target.** Masks and blends between materials are not supported.
- **Relies on sand3d internals** for [§6.3](#63-surviving-sand3d); the test guards it.

## 11. Next steps

- Blended (triplanar-style) projection to hide the seams. glTF still needs one UV set, so this means baking.
- Wire AO into glTF through Blender's "glTF Material Output" group.
- A `texture-matters --apply model.glb` path that textures an existing model without writing Python.
- Material-from-dataset demos: Sandflow's 100K programs with texture-matters materials chosen per part.
