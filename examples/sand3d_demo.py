"""sand3d objects wearing texture-matters materials.

Makes PBR maps from the photos in examples/photos, builds four small sand3d objects,
renders each one in each material (a gallery), then a scene of all of them, exported
as GLB by sand3d's own exporter with the textures inside.

    pip install -e ".[sand3d]"        # Python 3.11 or 3.13 (bpy has no 3.12 wheel)
    python examples/sand3d_demo.py --out out/sand3d_demo

Writes maps/, gallery.jpg, scene.png and scene.glb in --out. CPU Cycles, about a
minute at the default settings.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import bpy
import numpy as np
import sand3d as s3d
from PIL import Image, ImageDraw

from texture_matters import image_to_pbr
from texture_matters.blender import apply_pbr
from texture_matters.export import export

HERE = Path(__file__).parent


# ------------------------------------------------------------------ objects (millimetres)

def planter(d=300, h=260, wall=12, foot=15):
    r = d / 2
    profile = s3d.poly([(0, 0), (r * 0.8, 0), (r, h), (r - wall, h), (r * 0.8 - wall, foot), (0, foot)])
    return s3d.revolve("planter", profile)


def bench(w=900, d=320, t=50, h=420, leg=70):
    seat = s3d.at(s3d.box("seat", w, d, t), z=h - t)
    s3d.fillet(seat, 6)
    legs = [s3d.at(s3d.box(f"leg_{i}", leg, d - 40, h - t), x=side * (w / 2 - 110))
            for i, side in enumerate((-1, 1))]
    return s3d.assembly("bench", seat, *legs).root


def stele(w=420, d=140, h=760, window=200):
    slab = s3d.box("stele", w, d, h)
    arch = s3d.at(s3d.cylinder("arch", window, d + 20), y=(d + 20) / 2, z=h * 0.62, rx=90)
    slot = s3d.at(s3d.box("slot", window, d + 20, h * 0.25), z=h * 0.37)
    s3d.cut(slab, arch, slot)
    s3d.fillet(slab, 4, edges="top")
    return slab


def boulder(d=420):
    return s3d.at(s3d.sphere("boulder", d), scale=(1.0, 0.75, 0.55))


OBJECTS = {"planter": planter, "bench": bench, "stele": stele, "boulder": boulder}


# ------------------------------------------------------------------ rendering

def bbox(obs):
    bpy.context.view_layer.update()  # matrix_world lags behind sand3d's placements until then
    pts = []
    for ob in obs:
        M = np.array(ob.matrix_world)
        box = np.array([c[:] for c in ob.bound_box])
        pts.append(box @ M[:3, :3].T + M[:3, 3])
    pts = np.concatenate(pts)
    return pts.min(0), pts.max(0)


def tree(ob):
    return [ob, *ob.children_recursive]


def setup_scene(samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    sc.world = sc.world or bpy.data.worlds.new("world")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.62, 0.66, 0.72, 1)
    bg.inputs["Strength"].default_value = 0.7

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.0
    sun.data.angle = math.radians(3)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
    sc.collection.objects.link(sun)

    floor = bpy.data.objects.new("floor", bpy.data.meshes.new("floor"))
    s = 1e5
    floor.data.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("floor")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.38, 0.38, 0.37, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
    floor.data.materials.append(m)
    sc.collection.objects.link(floor)

    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    cam.data.lens = 50
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def frame(cam, obs, w, h, elevation=24, azimuth=-38, margin=1.1):
    """Aim from (elevation, azimuth) and fit the objects' boxes in a w x h frame."""
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = w, h
    el, az = math.radians(elevation), math.radians(azimuth)
    cam.rotation_euler = (math.pi / 2 - el, 0, az)
    bpy.context.view_layer.update()
    corners = []
    for ob in obs:
        M = np.array(ob.matrix_world)
        corners += [M[:3, :3] @ np.array(c) + M[:3, 3] for c in ob.bound_box]
    fit, _ = cam.camera_fit_coords(bpy.context.evaluated_depsgraph_get(),
                                   [v for c in corners for v in c])
    lo, hi = bbox(obs)
    back = np.array(cam.matrix_world)[:3, 2]  # the camera looks down its -Z
    depth = float(np.dot(np.array(fit) - (lo + hi) / 2, back))
    cam.location = np.array(fit) + back * depth * (margin - 1)  # pull back along the view axis
    dist = depth * margin
    cam.data.clip_start, cam.data.clip_end = dist * 0.01, dist * 100


def render(path):
    sc = bpy.context.scene
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return Image.open(path).convert("RGB")


def show_only(roots, keep):
    for r in roots.values():
        for ob in tree(r):
            ob.hide_render = r is not keep


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photos", type=Path, nargs="*",
                    default=[HERE / "photos" / "tidal_flat.jpg", HERE / "photos" / "mudflat.jpg"])
    ap.add_argument("--out", type=Path, default=Path("out/sand3d_demo"))
    ap.add_argument("--backend", default="classic")
    ap.add_argument("--tile", type=float, default=250.0, help="millimetres per texture repeat")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--size", type=int, default=480, help="gallery cell size in pixels")
    args = ap.parse_args()
    out = args.out
    (out / "renders").mkdir(parents=True, exist_ok=True)

    # 1. photos -> PBR maps
    manifests = {}
    for photo in args.photos:
        mat = image_to_pbr(photo, backend=args.backend, seamless=True)
        export(mat, out / "maps", name=photo.stem, preset="gltf")
        manifests[photo.stem] = out / "maps" / f"{photo.stem}.json"

    # 2. sand3d objects, side by side
    roots, x = {}, 0.0
    for name, build in OBJECTS.items():
        ob = build()
        lo, hi = bbox(tree(ob))
        s3d.at(ob, x=x - lo[0], z=-lo[2])
        x += (hi[0] - lo[0]) + 250
        roots[name] = ob

    cam = setup_scene(args.samples)

    # 3. gallery: every object in every material
    rows = []
    for mname, manifest in manifests.items():
        row = []
        for oname, root in roots.items():
            apply_pbr(root, manifest, tile=args.tile, normal_strength=1.2)
            show_only(roots, root)
            frame(cam, [o for o in tree(root) if o.type == "MESH"], args.size, args.size)
            row.append(render(out / "renders" / f"{oname}_{mname}.png"))
        rows.append((mname, row))
    gallery = contact(rows, list(roots), args.size)
    gallery.save(out / "gallery.jpg", quality=90)

    # 4. a scene: the objects in the first material on a slab in the second
    for r in roots.values():
        for ob in tree(r):
            ob.hide_render = False
    names = list(manifests)
    lo, hi = bbox([o for r in roots.values() for o in tree(r) if o.type == "MESH"])
    pad, t = 300, 60
    slab = s3d.at(s3d.box("slab", hi[0] - lo[0] + 2 * pad, hi[1] - lo[1] + 2 * pad, t),
                  x=(lo[0] + hi[0]) / 2, y=(lo[1] + hi[1]) / 2)
    for r in roots.values():
        s3d.transform(r, z=t)  # stand them on the slab
    s3d.fillet(slab, 8, edges="top")
    for r in roots.values():
        apply_pbr(r, manifests[names[0]], tile=args.tile, normal_strength=1.2)
    apply_pbr(slab, manifests[names[-1]], tile=args.tile * 2, normal_strength=1.2)
    scene = s3d.assembly("scene", slab, *roots.values())
    frame(cam, [o for o in tree(scene.root) if o.type == "MESH"], args.size * 3, args.size * 3 * 9 // 16,
          elevation=30, margin=1.05)
    render(out / "scene.png")
    s3d.export(scene, str(out / "scene.glb"))
    print(f"wrote {out / 'gallery.jpg'}, {out / 'scene.png'}, {out / 'scene.glb'}")


def contact(rows, columns, size, label=28):
    w, h = size * len(columns), (size + label) * len(rows)
    sheet = Image.new("RGB", (w, h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for r, (mname, cells) in enumerate(rows):
        y = r * (size + label)
        for c, img in enumerate(cells):
            sheet.paste(img, (c * size, y + label))
            draw.text((c * size + 8, y + 7), f"{columns[c]} · {mname}", fill=(230, 230, 230))
    return sheet


if __name__ == "__main__":
    main()
