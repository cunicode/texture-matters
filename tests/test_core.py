import numpy as np

from texture_matters import image_to_pbr, ops
from texture_matters.backends.marigold import height_from_normals
from texture_matters.export import PRESETS, export


def bump(n=128):
    y, x = np.mgrid[0:n, 0:n]
    return np.exp(-(((x - n / 2) ** 2 + (y - n / 2) ** 2) / (2 * (n / 8) ** 2))).astype(np.float32)


def test_normal_points_away_from_bump_opengl():
    n = ops.normal_from_height(bump(), strength=4.0) * 2 - 1
    c = 64
    assert n[c, c - 20, 0] < 0  # left slope faces left (-X)
    assert n[c, c + 20, 0] > 0  # right slope faces right (+X)
    assert n[c - 20, c, 1] > 0  # upper slope faces up (+Y, OpenGL)
    assert n[c + 20, c, 1] < 0
    assert np.all(n[..., 2] > 0)


def test_flip_green_is_involution():
    n = ops.normal_from_height(bump())
    assert np.allclose(ops.flip_green(ops.flip_green(n)), n)


def test_height_normal_roundtrip():
    h = bump()
    n = ops.normal_from_height(h, strength=4.0, wrap=True)
    h2 = height_from_normals(n)
    assert np.corrcoef(h.ravel(), h2.ravel())[0, 1] > 0.95


def test_seamless_edges_continuous():
    rng = np.random.default_rng(0)
    img = rng.random((128, 160, 3)).astype(np.float32)
    img += np.linspace(0, 1, 160)[None, :, None]  # strong gradient = worst case seam
    s = ops.make_seamless(img / img.max())
    # wrap-around jump must be no bigger than a typical neighbour step
    wrap_jump = np.abs(s[:, 0] - s[:, -1]).mean()
    inner_jump = np.abs(np.diff(s, axis=1)).mean()
    assert wrap_jump < inner_jump * 1.5


def test_pipeline_and_presets(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.random((96, 96, 3)).astype(np.float32)
    mat = image_to_pbr(img, seamless=True)
    for name, arr in mat.maps().items():
        assert arr.shape[:2] == (96, 96), name
        assert arr.min() >= 0 and arr.max() <= 1, name
    for preset in PRESETS:
        man = export(mat, tmp_path / preset, name="t", preset=preset)
        for f in man["files"].values():
            assert (tmp_path / preset / f).exists()


def test_detrend_removes_tilt_and_curvature():
    from texture_matters.backends.depth import _detrend

    y, x = np.mgrid[0:200, 0:300].astype(np.float32)
    surface = 0.3 * x - 0.2 * y + 0.001 * (y - 80) ** 2
    detail = bump(64)
    z = surface.copy()
    z[60:124, 100:164] += detail * 5
    residual = z - _detrend(z)
    assert np.abs(residual[:40, :]).max() < 0.5  # far from the bump the fitted surface is gone
    assert residual[92, 132] > 3  # the bump survives


def test_fine_detail_is_highpass():
    from texture_matters.backends.depth import fine_detail

    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    smooth = np.repeat((x / 256)[..., None], 3, -1)  # a slow gradient has no fine detail
    assert np.abs(fine_detail(smooth, wrap=False)[16:-16, 16:-16]).max() < 0.01


def test_cli_rejects_out_of_range_values(tmp_path, capsys):
    import pytest

    from texture_matters.cli import main

    for bad in (["--blend", "0.9"], ["--roughness", "2"], ["--metallic", "-0.1"],
                ["--detail-mix", "1.5"], ["--size", "0"], ["--size", "12.5"], ["--normal-strength", "-1"],
                ["--roughness", "abc"]):
        with pytest.raises(SystemExit) as exc:
            main(["x.png", *bad])
        assert exc.value.code == 2, bad
    assert "out of range" in capsys.readouterr().err


def test_cli_runs_end_to_end(tmp_path):
    from PIL import Image

    from texture_matters.cli import main

    rng = np.random.default_rng(2)
    Image.fromarray((rng.random((64, 80, 3)) * 255).astype(np.uint8)).save(tmp_path / "rock.png")
    code = main([str(tmp_path / "rock.png"), "-o", str(tmp_path / "out"), "--seamless",
                 "--blend", "0.5", "--roughness", "0", "--metallic", "1", "-p", "gltf"])
    assert code == 0
    assert (tmp_path / "out" / "rock_orm.png").exists()


def test_cli_same_name_inputs_do_not_overwrite(tmp_path):
    from PIL import Image

    from texture_matters.cli import main

    rng = np.random.default_rng(3)
    for sub, ext in (("a", "png"), ("b", "png"), ("b", "jpg")):
        (tmp_path / sub).mkdir(exist_ok=True)
        Image.fromarray((rng.random((48, 48, 3)) * 255).astype(np.uint8)).save(tmp_path / sub / f"rock.{ext}")
    a = str(tmp_path / "a" / "rock.png")
    code = main([a, a, str(tmp_path / "b"), "-o", str(tmp_path / "out"), "--no-preview"])
    assert code == 0
    dirs = sorted(d.name for d in (tmp_path / "out").iterdir())
    assert dirs == ["rock", "rock_2", "rock_3"]  # the repeated input runs once
    assert (tmp_path / "out" / "rock_3" / "rock_3_albedo.png").exists()
