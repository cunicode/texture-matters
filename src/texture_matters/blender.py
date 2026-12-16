"""Put texture-matters maps on Blender objects, sand3d parts included.

    from texture_matters.blender import apply_pbr
    apply_pbr(part, "out/sand.json", tile=300)    # one repeat every 300 scene units

`part` can be a Blender object, a sand3d part, group or assembly handle, or a list
of them. Every mesh under it gets box-projected UVs in world space, so parts that
touch continue the same texture. All the meshes share one Principled BSDF material
wired to the maps of an export manifest (any preset). The material carries a sand3d
material tag, so `sand3d.export` and sand3d's later verbs keep it.

Call it after the geometry is final. sand3d edits that rebuild a mesh (`cut`,
`fillet`, ...) drop its UVs. `load_maps` needs no Blender. Everything else imports
`bpy`, which needs the `sand3d` extra or a Blender Python.

Full documentation: docs/sand3d.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: map role -> file key per export preset, plus how to read roughness/metallic/normal
_LAYOUT = {
    "separate": dict(base="albedo", normal="normal", roughness=("roughness", None), metallic=("metallic", None),
                     height="height", dx=False),
    "gltf": dict(base="baseColor", normal="normal", roughness=("orm", "G"), metallic=("orm", "B"),
                 height="height", dx=False),
    "unreal": dict(base="BaseColor", normal="Normal", roughness=("ORM", "G"), metallic=("ORM", "B"),
                   height="Height", dx=True),
    "unity": dict(base="BaseMap", normal="Normal", roughness=("MaskMap", "1-A"), metallic=("MaskMap", "R"),
                  height="Height", dx=False),
}

#: sand3d custom property holding a material tag (sand3d.materials.TAG)
_S3D_TAG = "s3d_material"


def load_maps(source: str | Path) -> dict:
    """Read an export manifest: a `name.json` path, or its stem (`out/sand`), or a folder
    holding exactly one manifest. Returns {"name", "preset", "files": {key: Path}, "dir"}."""
    p = Path(source)
    if p.is_dir():
        found = [f for f in p.glob("*.json") if _is_manifest(f)]
        if len(found) != 1:
            raise FileNotFoundError(f"{p}: expected one texture-matters manifest, found {len(found)}")
        p = found[0]
    elif p.suffix != ".json":
        p = p.with_suffix(".json")
    man = json.loads(p.read_text())
    if man.get("preset") not in _LAYOUT:
        raise ValueError(f"{p}: unknown preset {man.get('preset')!r}")
    files = {k: p.parent / v for k, v in man["files"].items() if not k.startswith("preview")}
    for f in files.values():
        if not f.exists():
            raise FileNotFoundError(f)
    return {"name": man["name"], "preset": man["preset"], "files": files, "dir": p.parent, "manifest": p}


def _is_manifest(f: Path) -> bool:
    try:
        m = json.loads(f.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(m, dict) and "preset" in m and "files" in m


def _meshes(target) -> list:
    """Mesh objects in `target`'s tree: objects, sand3d handles (`.root`), lists."""
    if isinstance(target, (list, tuple)):
        out = []
        for t in target:
            out += [m for m in _meshes(t) if m not in out]
        return out
    ob = getattr(target, "root", target)
    tree = [ob, *ob.children_recursive]
    return [o for o in tree if o.type == "MESH"]


def box_uv(ob, tile: float, uv_name: str = "TM_UV") -> None:
    """World-space box projection: each face is mapped along the axis its normal points
    most along, one UV unit per `tile` scene units. The layer is made active for render."""
    me = ob.data
    n_loops, n_polys = len(me.loops), len(me.polygons)
    if not n_loops:
        return
    vi = np.empty(n_loops, np.int64)
    me.loops.foreach_get("vertex_index", vi)
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    starts = np.empty(n_polys, np.int64)
    totals = np.empty(n_polys, np.int64)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", totals)
    pn = np.empty(n_polys * 3, np.float64)
    me.polygons.foreach_get("normal", pn)

    M = np.array(ob.matrix_world, np.float64)
    wco = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    wn = pn.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])  # normals transform by the inverse transpose
    axis = np.abs(wn).argmax(1)
    sign = np.where(wn[np.arange(n_polys), axis] < 0, -1.0, 1.0)

    first = np.repeat(np.cumsum(totals) - totals, totals)
    loop_at = np.repeat(starts, totals) + (np.arange(n_loops) - first)
    poly = np.empty(n_loops, np.int64)
    poly[loop_at] = np.repeat(np.arange(n_polys), totals)

    p, a, s = wco[vi], axis[poly], sign[poly]
    u = np.select([a == 0, a == 1], [p[:, 1] * s, -p[:, 0] * s], p[:, 0])
    v = np.select([a == 2], [p[:, 1] * s], p[:, 2])
    uv = np.stack([u, v], 1) / float(tile)

    layer = me.uv_layers.get(uv_name) or me.uv_layers.new(name=uv_name)
    layer.data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.uv_layers.active = layer
    layer.active_render = True


def pbr_material(source, *, name: str | None = None, normal_strength: float = 1.0, bump: float = 0.0):
    """A Principled BSDF material wired to a manifest's maps; reused when called again
    with the same maps and settings. `bump` > 0 adds the height map as a bump on top of
    the normal map (render only, glTF ignores it)."""
    import bpy

    maps = load_maps(source)
    lay = _LAYOUT[maps["preset"]]
    files = maps["files"]
    key = json.dumps({"manifest": str(maps["manifest"].resolve()), "normal": normal_strength, "bump": bump},
                     sort_keys=True)
    for m in bpy.data.materials:
        if m.get("texture_matters") == key:
            return m

    m = bpy.data.materials.new(name or f"tm_{maps['name']}")
    m["texture_matters"] = key
    # sand3d resolves materials by tag: an object tagged with this exact string keeps this material
    m[_S3D_TAG] = json.dumps({"kind": "plastic", "texture_matters": key}, sort_keys=True)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    links = nt.links
    texco = nt.nodes.new("ShaderNodeUVMap")
    texco.uv_map = "TM_UV"
    images: dict[str, object] = {}

    def image(key: str, non_color: bool):
        if key not in images:
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.load(str(files[key]), check_existing=True)
            if non_color:
                t.image.colorspace_settings.name = "Non-Color"
            links.new(texco.outputs["UV"], t.inputs["Vector"])
            images[key] = t
        return images[key]

    links.new(image(lay["base"], False).outputs["Color"], bsdf.inputs["Base Color"])

    splits: dict[str, object] = {}
    for socket, (key, chan) in (("Roughness", lay["roughness"]), ("Metallic", lay["metallic"])):
        tex = image(key, True)
        if chan is None:
            out = tex.outputs["Color"]
        elif chan == "1-A":
            inv = nt.nodes.new("ShaderNodeMath")
            inv.operation = "SUBTRACT"
            inv.inputs[0].default_value = 1.0
            links.new(tex.outputs["Alpha"], inv.inputs[1])
            out = inv.outputs[0]
        else:
            if key not in splits:
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                links.new(tex.outputs["Color"], sep.inputs["Color"])
                splits[key] = sep
            out = splits[key].outputs[{"R": "Red", "G": "Green", "B": "Blue"}[chan]]
        links.new(out, bsdf.inputs[socket])

    ntex = image(lay["normal"], True)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.uv_map = "TM_UV"
    nmap.inputs["Strength"].default_value = normal_strength
    if lay["dx"]:  # DirectX normals: flip green back to OpenGL, what Blender reads
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        comb = nt.nodes.new("ShaderNodeCombineColor")
        links.new(ntex.outputs["Color"], sep.inputs["Color"])
        links.new(sep.outputs["Green"], inv.inputs[1])
        links.new(sep.outputs["Red"], comb.inputs["Red"])
        links.new(inv.outputs[0], comb.inputs["Green"])
        links.new(sep.outputs["Blue"], comb.inputs["Blue"])
        links.new(comb.outputs["Color"], nmap.inputs["Color"])
    else:
        links.new(ntex.outputs["Color"], nmap.inputs["Color"])
    normal_out = nmap.outputs["Normal"]

    if bump > 0 and lay["height"] in files:
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = min(1.0, bump)
        links.new(image(lay["height"], True).outputs["Color"], b.inputs["Height"])
        links.new(normal_out, b.inputs["Normal"])
        normal_out = b.outputs["Normal"]
    links.new(normal_out, bsdf.inputs["Normal"])
    return m


def apply_pbr(target, source, *, tile: float | None = None, normal_strength: float = 1.0, bump: float = 0.0,
              name: str | None = None):
    """Give every mesh under `target` box UVs and the manifest's material; returns it.

    tile: scene units per repeat of the texture (sand3d: millimetres by default).
    None fits one repeat across the largest side of `target`'s bounding box."""
    obs = _meshes(target)
    if not obs:
        raise ValueError("apply_pbr: no mesh objects under target")
    if tile is None:
        tile = _extent(obs)
    if not tile or tile <= 0:
        raise ValueError(f"apply_pbr: tile must be > 0, not {tile!r}")
    mat = pbr_material(source, name=name, normal_strength=normal_strength, bump=bump)
    for ob in obs:
        box_uv(ob, tile)
        ob[_S3D_TAG] = mat[_S3D_TAG]
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        if len(ob.data.polygons):
            ob.data.polygons.foreach_set("material_index", np.zeros(len(ob.data.polygons), np.int32))
    return mat


def _extent(obs) -> float:
    pts = []
    for ob in obs:
        M = np.array(ob.matrix_world, np.float64)
        box = np.array([c[:] for c in ob.bound_box], np.float64)
        pts.append(box @ M[:3, :3].T + M[:3, 3])
    pts = np.concatenate(pts)
    return float((pts.max(0) - pts.min(0)).max())
