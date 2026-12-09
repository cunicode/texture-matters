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


def test_chord_tiling(tmp_path, monkeypatch):
    import numpy as np
    from texture_matters.backends import chord

    for n in (500, 1024, 1025, 2048, 3000):
        st = chord.tile_starts(n)
        assert st[0] == 0 and st[-1] == max(n - 1024, 0)
        assert all(b - a <= 1024 - 128 for a, b in zip(st, st[1:]))

    # stub CHORD that echoes the input as every map: blending must reproduce the input
    (tmp_path / "test.py").write_text(
        "import sys, pathlib\nfrom PIL import Image\n"
        "a = sys.argv[sys.argv.index('--input-dir')+1]; o = pathlib.Path(sys.argv[sys.argv.index('--output-dir')+1])\n"
        "for f in pathlib.Path(a).glob('*.png'):\n"
        "    d = o/f.stem; d.mkdir(parents=True); im = Image.open(f)\n"
        "    im.save(d/'basecolor.png'); im.save(d/'normal.png'); im.convert('L').save(d/'roughness.png')\n"
    )
    monkeypatch.setenv("TM_CHORD", str(tmp_path))
    rgb = np.random.default_rng(0).random((1300, 2100, 3)).astype(np.float32)
    out = chord.run_chord(rgb)
    assert out["albedo"].shape == rgb.shape
    assert np.abs(out["albedo"] - rgb).max() < 0.01
    assert out["roughness"].shape == rgb.shape[:2]


def _toy_material(seed=0, size=96):
    import numpy as np
    from scipy import ndimage
    from texture_matters import image_to_pbr

    rng = np.random.default_rng(seed)
    img = ndimage.gaussian_filter(rng.random((size, size, 3)), (2, 2, 0)).astype(np.float32)
    return image_to_pbr(img / img.max())


def test_vary_is_new_and_valid():
    import numpy as np
    from texture_matters import vary

    m = _toy_material()
    a, b = vary(m, seed=1, size=(80, 64), patch=32), vary(m, seed=2, size=(80, 64), patch=32)
    assert a.albedo.shape == (64, 80, 3) and a.normal.shape == (64, 80, 3)
    assert not np.allclose(a.albedo, b.albedo)
    assert np.allclose(a.albedo, vary(m, seed=1, size=(80, 64), patch=32).albedo)  # deterministic
    n = a.normal * 2 - 1
    assert np.allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-3)
    for k in ("roughness", "metallic", "height", "ao"):
        assert 0 <= getattr(a, k).min() and getattr(a, k).max() <= 1


def test_mix_blends_all_sources():
    import numpy as np
    from texture_matters import mix

    ms = [_toy_material(i) for i in range(3)]
    out = mix(ms, seed=3)
    assert out.albedo.shape == ms[0].albedo.shape
    assert np.allclose(np.linalg.norm(out.normal * 2 - 1, axis=-1), 1, atol=1e-3)
    lo, hi = min(m.albedo.min() for m in ms), max(m.albedo.max() for m in ms)
    assert lo - 1e-5 <= out.albedo.min() and out.albedo.max() <= hi + 1e-5
    assert np.allclose(mix(ms, seed=3).albedo, out.albedo) and not np.allclose(mix(ms, seed=4).albedo, out.albedo)
