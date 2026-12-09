import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")


def test_set_tiling_makes_convs_shift_equivariant():
    from texture_matters.generate import set_tiling

    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(8, 3, 3, padding=1)).eval()
    x = torch.randn(1, 3, 32, 32)
    shift = lambda t: torch.roll(t, (7, 11), (2, 3))  # noqa: E731
    with torch.no_grad():
        assert not torch.allclose(net(shift(x)), shift(net(x)), atol=1e-5)  # zero padding: edges break it
        assert set_tiling(net) == 2
        assert torch.allclose(net(shift(x)), shift(net(x)), atol=1e-5)      # circular: a torus
        set_tiling(net, on=False)
        assert not torch.allclose(net(shift(x)), shift(net(x)), atol=1e-5)


def test_vae_decodes_tileably():
    from diffusers import AutoencoderKL

    from texture_matters.generate import set_tiling

    vae = AutoencoderKL(block_out_channels=(8, 16), down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                        latent_channels=4, norm_num_groups=4, layers_per_block=1, mid_block_add_attention=False).eval()
    set_tiling(vae)
    z = torch.randn(1, 4, 16, 16)
    with torch.no_grad():
        a = vae.decode(torch.roll(z, (3, 5), (2, 3))).sample
        b = torch.roll(vae.decode(z).sample, (6, 10), (2, 3))  # decoder upsamples 2x
    assert torch.allclose(a, b, atol=1e-4)


def test_average_embeds():
    from texture_matters.generate import average_embeds

    a, b = [torch.zeros(2, 1, 4)], [torch.ones(2, 1, 4) * 2]
    assert torch.allclose(average_embeds([a, b])[0], torch.ones(2, 1, 4))
    assert torch.allclose(average_embeds([a, b], [3, 1])[0], torch.ones(2, 1, 4) * 0.5)


def test_cli_gen_wiring(tmp_path, monkeypatch):
    from PIL import Image

    import texture_matters.generate as g
    from texture_matters.cli import main

    calls = []

    def fake(images, **kw):
        calls.append((len(images), kw["seed"], kw["prompt"]))
        return np.random.default_rng(kw["seed"]).random((64, 64, 3)).astype(np.float32)

    monkeypatch.setattr(g, "generate", fake)
    for n in ("a", "b"):
        Image.new("RGB", (40, 40), (90, 60, 30)).save(tmp_path / f"{n}.png")
    out = tmp_path / "o"
    assert main([str(tmp_path / "a.png"), str(tmp_path / "b.png"), "--gen", "--variations", "2", "--seed", "10", "--prompt", "mossy rock", "-o", str(out), "--no-preview"]) == 0
    assert calls == [(2, 10, "mossy rock"), (2, 11, "mossy rock")]
    assert (out / "gen_gen1_albedo.png").exists() and (out / "gen_gen2_normal_gl.png").exists()
    assert main(["--gen", "--prompt", "wet slate", "-o", str(out), "--no-preview"]) == 0 and calls[-1][0] == 0
