import json

import numpy as np
import pytest

from texture_matters import image_to_pbr
from texture_matters.blender import load_maps
from texture_matters.export import PRESETS, export


@pytest.fixture(scope="module")
def material():
    rng = np.random.default_rng(2)
    return image_to_pbr(rng.random((64, 64, 3)).astype(np.float32), seamless=True)


@pytest.mark.parametrize("preset", PRESETS)
def test_load_maps_every_preset(tmp_path, material, preset):
    export(material, tmp_path, name="m", preset=preset)
    for source in (tmp_path / "m.json", tmp_path / "m", tmp_path):
        maps = load_maps(source)
        assert maps["preset"] == preset
        assert all(f.exists() for f in maps["files"].values())
        assert not any(k.startswith("preview") for k in maps["files"])


def test_load_maps_missing_file(tmp_path, material):
    man = export(material, tmp_path, name="m", preset="gltf")
    (tmp_path / man["files"]["orm"]).unlink()
    with pytest.raises(FileNotFoundError):
        load_maps(tmp_path / "m.json")


def test_apply_pbr_survives_sand3d_export(tmp_path, material):
    s3d = pytest.importorskip("sand3d")
    import struct

    from texture_matters.blender import apply_pbr

    export(material, tmp_path, name="m", preset="gltf")
    a = s3d.box("a", 100, 100, 10)
    b = s3d.at(s3d.box("b", 50, 50, 50), z=10)
    root = s3d.assembly("r", a, b)
    s3d.material(root, "oak")  # the textured part sits under a tagged assembly
    mat = apply_pbr(a, tmp_path / "m", tile=50)
    s3d.at(s3d.box("c", 5, 5, 5), z=100)  # a later verb re-resolves materials
    assert list(a.data.materials) == [mat]
    assert a.data.uv_layers.active.name == "TM_UV"
    uv = np.empty(len(a.data.loops) * 2, np.float32)
    a.data.uv_layers.active.data.foreach_get("uv", uv)
    assert np.ptp(uv) == pytest.approx(2.0, abs=1e-3)  # 100 mm box, 50 mm tile

    glb = tmp_path / "r.glb"
    s3d.export(root, str(glb))
    data = glb.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + n])
    mats = {m["name"]: m for m in gltf["materials"]}
    assert "baseColorTexture" in mats[mat.name]["pbrMetallicRoughness"]
    assert "normalTexture" in mats[mat.name]
    assert "oak" in mats
