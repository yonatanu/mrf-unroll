import pytest
import torch

from mrf_unroll._core.denoiser import Denoiser, UnrolledModel
from mrf_unroll._core.misc import channels_to_complex, complex_to_channels


class Shrink(torch.nn.Module):
    def forward(self, x, step_idx):
        return x * (0.55 + 0.01 * step_idx)


def wrapper(tile_size):
    model = Denoiser.__new__(Denoiser)
    torch.nn.Module.__init__(model)
    model.denoiser_bfloat16 = False
    model.model, model.tile_size, model.overlap = Shrink(), tile_size, 2
    return model


def reference(x, step):
    phasor = Denoiser.phasor(x)
    channels = complex_to_channels(x * phasor, dim=1)
    centered = channels - channels.mean()
    std = centered.std()
    pred = Shrink()(centered / std, step) * std + channels.mean()
    return channels_to_complex(pred, dim=1) * phasor.conj()


def test_streamed_normalization_and_tiling():
    x = torch.randn(5, 21, 9, 11, dtype=torch.complex64)
    x[:, 0] = 0
    step = torch.tensor([2])
    expected = reference(x[None], step)[0]
    for size in (None, 8):
        torch.testing.assert_close(
            wrapper(size)(x, step), expected, atol=2e-6, rtol=2e-6
        )


def test_unrolled_update_preserves_adjoint():
    class Operator:
        def __call__(self, x):
            return 0.5j * x

        def H(self, y):
            return -0.5j * y

    model = UnrolledModel.__new__(UnrolledModel)
    torch.nn.Module.__init__(model)
    model.denoiser = wrapper(None)
    model.step_sizes = torch.tensor([2.0, 1.0])
    adjoint = torch.randn(5, 6, 7, 8, dtype=torch.complex64)
    before = adjoint.clone()
    x = reference((adjoint * 2)[None], torch.tensor([0]))[0]
    for i, tau in enumerate(model.step_sizes, 1):
        x = reference((x - tau * (0.25 * x - adjoint))[None], torch.tensor([i]))[0]
    torch.testing.assert_close(model(Operator(), adjoint, 2.0), x, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(adjoint, before)


def test_tile_blending_matches_weighted_average_on_thin_volume():
    from itertools import product

    from mrf_unroll._core.tiling import blend_ramp, tiled_apply

    x = torch.randn(1, 5, 13, 11, 2, dtype=torch.complex64)

    def filter_tile(tile):
        return tile - tile.mean(dim=(-3, -2, -1), keepdim=True)

    expected = torch.zeros_like(x)
    total = torch.zeros_like(x[0, 0].real)
    ramp = blend_ramp(8, 3, x.device)
    short = blend_ramp(2, 3, x.device)
    weight = ramp[:, None, None] * ramp[None, :, None] * short[None, None, :]
    for a, b in product([0, 5], [0, 3]):
        box = (..., slice(a, a + 8), slice(b, b + 8), slice(None))
        expected[box] += filter_tile(x[box]) * weight
        total[box] += weight
    torch.testing.assert_close(tiled_apply(filter_tile, x, 8, 3), expected / total)


def test_compile_cache_rejected_by_torch(tmp_path, monkeypatch):
    from mrf_unroll._core.compile_cache import load_mega_cache

    (tmp_path / "mega_cache.bin").write_bytes(b"damaged")
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda data: None)
    assert not load_mega_cache(tmp_path)


def test_bfloat16_matches_training_normalization_before_denoising():
    class Conv(torch.nn.Conv3d):
        def forward(self, x, step_idx):
            assert torch.is_autocast_enabled("cpu")
            return super().forward(x)

    model = wrapper(None)
    model.denoiser_bfloat16 = True
    model.model = Conv(10, 10, 1)
    x = torch.randn(5, 19, 7, 11, dtype=torch.complex64)
    step = torch.tensor([2])
    phase = model.phasor(x[None])
    channels = complex_to_channels(x[None] * phase, dim=1)
    mean = channels.mean((1, 2, 3, 4), keepdim=True)
    centered = channels - mean
    std = centered.std((1, 2, 3, 4), keepdim=True).clamp_min(1e-10)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model.model(centered / std, step)
    expected = channels_to_complex(out.float() * std + mean, dim=1) * phase.conj()
    torch.testing.assert_close(model(x, step), expected[0], atol=0, rtol=0)


def test_7t_map_fitter_uses_native_five_coefficients(monkeypatch):
    from mrf_unroll import fit_maps

    Matcher = pytest.importorskip("mrfit").Matcher
    pytest.importorskip("antstorch.bspline_flows")
    import mrfit.matcher

    monkeypatch.setattr(mrfit.matcher, "correct_pd_map", lambda x, *args, **kwargs: x)
    data = torch.randn(5, 3, 4, 6, dtype=torch.complex64)
    b1 = torch.full(data.shape[1:], 0.86)
    actual = fit_maps(data, b1, protocol="siemens-05mm", device="cpu")

    ref = Matcher("fisp-7t-small", device="cpu").match(data, b1)
    for field in ("t1", "t2", "pd"):
        torch.testing.assert_close(getattr(actual, field), getattr(ref, field))
