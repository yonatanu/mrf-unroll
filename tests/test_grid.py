import pytest
import torch

from mrf_unroll._core.b0 import B0Timeseg, segment_helper
from mrf_unroll._core.nufft import GriddedNUFFT, ravel


def test_ravel_coordinate_axis_and_large_grid():
    coordinates = torch.zeros((3, 2, 4), dtype=torch.int32)
    coordinates[0] = -1
    expected = torch.full((2, 4), 2047 * 2048**2, dtype=torch.int64)
    torch.testing.assert_close(ravel(coordinates, (2048,) * 3, dim=0), expected)
    for dtype in (torch.int8, torch.int16, torch.int32):
        wrapped = ravel(torch.tensor([[-1, -1, -1]], dtype=dtype), (220,) * 3, -1)
        assert wrapped.item() == 220**3 - 1


@pytest.mark.parametrize("shared", [None, 1])
@pytest.mark.parametrize("shape", [(5, 7), (6, 7), (6, 10)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_gridded_fft_against_direct_dft(shared, shape, dtype):
    k = torch.tensor([[1, -2], [-3, 1], [1, -2], [17, -23], [0, 0]], dtype=torch.int32)
    if shared is not None:
        k = torch.stack([k.roll(i, 0) for i in range(shared)])
    op = GriddedNUFFT(
        k,
        shape,
        shared_batch_shape=("B",) if shared else (),
        in_batch_shape=("A",),
        out_batch_shape=("K",),
        grid_oversamp=1.5,
        image_batch_chunk=1,
        phase_dtype=dtype,
    )
    x = torch.randn((*k.shape[:-2], 3, *shape), dtype=dtype)
    pixels = torch.stack(
        torch.meshgrid(*(torch.arange(n) - n // 2 for n in shape), indexing="ij"), -1
    ).reshape(-1, 2)
    grid = torch.tensor([round(n * 1.5) for n in shape], dtype=torch.float64)
    phase = (k / grid) @ pixels.double().T
    fourier = torch.exp(-2j * torch.pi * phase) / (shape[0] * shape[1]) ** 0.5
    fourier = fourier.to(dtype)
    y = torch.randn_like(op(x))
    tol = 2e-12 if dtype == torch.complex128 else 3e-6
    torch.testing.assert_close(op(x), x.flatten(-2) @ fourier.mT, rtol=tol, atol=tol)
    torch.testing.assert_close(
        op.H(y), (y @ fourier.conj()).reshape_as(x), rtol=tol, atol=tol
    )


def test_segment_count_and_padding():
    x = torch.arange(2 * 13 * 3).reshape(2, 13, 3)
    chunks, padding = segment_helper(x, 8, dim=1)
    assert chunks.shape == (8, 2, 2, 3)
    assert padding == 3
    joined = chunks.movedim(0, 1).flatten(1, 2)
    torch.testing.assert_close(joined[:, :13], x)
    assert not joined[:, 13:].count_nonzero()


def test_b0_phase_rounds_after_time_and_field_product():
    field = torch.linspace(-492.25, 483.0, 257).reshape(1, -1)
    times = B0Timeseg.get_segment_ts(3446, 2e-6, 8)
    op = B0Timeseg.from_b0_map(field, times, ("A", "C"))
    centers = (torch.arange(8, dtype=torch.float64) + 0.5) * (3446 * 2e-6 / 8)
    ref = torch.exp(2j * torch.pi * centers[:, None] * field.double())
    assert op.phase_map.dtype == torch.complex64
    torch.testing.assert_close(
        op.phase_map.reshape(8, -1), ref.cfloat(), rtol=0, atol=1e-8
    )


def test_b0_normal_and_spatial_split():
    op = B0Timeseg.from_b0_map(
        torch.randn(5, 7), torch.tensor([0.0, 0.01, 0.02]), ("A",)
    )
    x = torch.randn(2, 5, 7, dtype=torch.complex64)
    torch.testing.assert_close(op.H(op(x)), 3 * x)
    spatial = [slice(1, 4), slice(2, 6)]
    part = type(op).split(
        op, dict(zip((op.oshape[0], *op.oshape[-2:]), (slice(1, 3), *spatial)))
    )
    torch.testing.assert_close(part(x[:, 1:4, 2:6]), op(x)[1:3, :, 1:4, 2:6])


@pytest.mark.parametrize("batch", [(), (2,), (2, 4)])
def test_b0_broadcast_over_batch_axes(batch):
    shape = (5, 7)
    field = torch.randn(*shape)
    times = torch.tensor([0.0, 0.017, 0.028])
    phase = torch.exp(2j * torch.pi * field * times[:, None, None])
    x = torch.randn(*batch, *shape, dtype=torch.complex64)
    expected = phase.reshape(3, *(1,) * len(batch), *shape) * x
    op = B0Timeseg.from_b0_map(field, times, ("A", "C")[: len(batch)])
    torch.testing.assert_close(op(x), expected)
    torch.testing.assert_close(op.H(expected), 3 * x)


def test_fft_split_rejects_partial_image_axis():
    op = GriddedNUFFT(torch.tensor([[0, 0]]), (5, 7), out_batch_shape=("K",))
    with pytest.raises(ValueError, match="Fourier image axis"):
        op.split(op, {op.im_shape[0]: slice(1, 3)})


def test_odd_fft_real_adjoint_with_shared_trajectories():
    k = torch.tensor([[[1], [-2]]])
    op = GriddedNUFFT(
        k,
        (5,),
        shared_batch_shape=("B",),
        in_batch_shape=(),
        out_batch_shape=("K",),
        phase_dtype=torch.float32,
    )
    samples = torch.tensor([[1.0, 0.5]])
    positions = torch.arange(5) - 2
    fourier = torch.exp(-2j * torch.pi * k * positions / 5) / 5**0.5
    expected = (samples[..., None] * fourier.conj()).sum(1)
    torch.testing.assert_close(op.H(samples), expected)


def test_fractional_grid_is_rejected_before_gridding():
    from mrf_unroll._core.trajectory import GRID_OVERSAMPLING, oversampled_size

    assert oversampled_size((220, 222, 300), GRID_OVERSAMPLING) == (330, 333, 450)
    with pytest.raises(ValueError, match="integer grid sizes"):
        oversampled_size((220, 221, 300), GRID_OVERSAMPLING)


def test_invalid_grid_coordinates_and_segment_count():
    with pytest.raises(ValueError, match="rank"):
        ravel(torch.zeros(2, 3, dtype=torch.long), (4, 4), -1)
    with pytest.raises(TypeError, match="integers"):
        ravel(torch.zeros(2, 3), (4, 4, 4), -1)
    with pytest.raises(ValueError, match="oversampling"):
        GriddedNUFFT(torch.zeros(1, 2), (4, 4), grid_oversamp=0.5)
    with pytest.raises(ValueError, match="Segment count"):
        segment_helper(torch.zeros(3), 4, 0)


def test_repeated_fft_samples_in_normal_operator():
    k = torch.tensor([[0, 0], [-2, 1], [-2, 1]])
    op = GriddedNUFFT(k, (6, 6), in_batch_shape=("A",), out_batch_shape=("K",))
    x = torch.randn(2, 6, 6, dtype=torch.complex64)
    y = op(x)
    # The two identical readouts must both contribute to the adjoint.
    one = GriddedNUFFT(k[:2], (6, 6), in_batch_shape=("A",), out_batch_shape=("K",))
    torch.testing.assert_close(op.H(y), one.H(y[:, :2] * torch.tensor([1, 2])))


def test_unsplit_segments_are_rejected():
    op = GriddedNUFFT(
        torch.zeros(2, 5, 2),
        (4, 4),
        shared_batch_shape=("B",),
        in_batch_shape=("A",),
        out_batch_shape=("K",),
    )
    with pytest.raises(ValueError, match="one time segment"):
        op(torch.ones(2, 1, 4, 4, dtype=torch.complex64))
    with pytest.raises(ValueError, match="one time segment"):
        op.H(torch.ones(2, 1, 5, dtype=torch.complex64))
