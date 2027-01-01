import pytest
import torch

from mrf_unroll._core.encoding import get_subspace_linop


@pytest.mark.parametrize("segments,chunk", [(1, 1), (2, 2)])
def test_adjoint_of_weighted_subspace_operator(segments, chunk):
    generator = torch.Generator().manual_seed(42)
    matrix = (8, 8, 8)

    def complex_rand(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.complex64)

    phi = complex_rand(3, 6)
    rotation = torch.linalg.qr(complex_rand(3, 3))[0]
    kspace = complex_rand(2, 6, 2, 8)
    A, weighted, unequalize = get_subspace_linop(
        trj=torch.randint(-3, 4, (6, 2, 8, 3), generator=generator).float(),
        phi=phi,
        mps=complex_rand(2, *matrix),
        ksp=kspace,
        dcf=torch.rand(6, 2, 8, generator=generator),
        max_eig=0.022,
        kappa=0.93,
        grid_oversamp=1.5,
        image_batch_chunk=chunk,
        batching={"C": 1, "B": 1},
        num_segments=segments,
        b0_map=torch.zeros(matrix),
        dt_s=2e-6,
        eq_matrix=rotation,
        double_precision_adjoint_sum=True,
    )
    x = complex_rand(3, *matrix)
    y = complex_rand(*weighted.shape)
    torch.testing.assert_close(
        torch.vdot(A(x).flatten(), y.flatten()),
        torch.vdot(x.flatten(), A.H(y).flatten()),
        rtol=1e-4,
        atol=1e-4,
    )
    torch.testing.assert_close(weighted.norm(), torch.tensor(1.0))
    torch.testing.assert_close(
        unequalize(x), torch.einsum("ij,jxyz->ixyz", rotation.mH, x)
    )


def test_sense_normal_keeps_coefficient_axis():
    from mrf_unroll._core.sense import SENSE

    op = SENSE(torch.randn(3, 5, 7, dtype=torch.complex64), in_batch_shape=("A",))
    x = torch.randn(2, 5, 7, dtype=torch.complex64)
    torch.testing.assert_close(op.H(op(x)), x * op.mps.abs().square().sum(0))


def test_basis_and_adjoint_reductions_round_only_after_cancellation():
    from mrf_unroll._core.encoding import TiledEncoding, _apply_basis

    parts = torch.tensor([1e8j, 1j, -1e8j], dtype=torch.complex64)
    result = _apply_basis(parts[:, None], torch.ones(1, 3, dtype=parts.dtype))
    torch.testing.assert_close(result, parts[1].view(1, 1))
    identity = torch.nn.Identity()
    total = TiledEncoding._apply_tiles(
        parts,
        [identity] * 3,
        [slice(i, i + 1) for i in range(3)],
        [slice(None)] * 3,
        (1,),
        accumulate_double=True,
    )
    torch.testing.assert_close(total, parts[1:2])


def test_operator_scale_for_fully_sampled_cartesian_grid():
    shape = (3, 3, 3)
    grid = torch.stack(torch.meshgrid(*(torch.arange(-1, 2),) * 3, indexing="ij"), -1)
    grid = grid.reshape(1, 1, -1, 3).float()
    kspace = torch.ones(1, 1, 1, 27, dtype=torch.complex64)
    kwargs = dict(
        trj=grid,
        mps=torch.ones(1, *shape, dtype=kspace.dtype),
        phi=torch.ones(1, 1, dtype=kspace.dtype),
        dcf=torch.ones(1, 1, 27),
        grid_oversamp=1.0,
        kappa=1.0,
        image_batch_chunk=1,
        double_precision_adjoint_sum=True,
        num_segments=1,
        b0_map=None,
        dt_s=1e-6,
        eq_matrix=torch.eye(1),
        batching={"C": 1, "B": 1},
    )
    op, _, _ = get_subspace_linop(ksp=kspace, max_eig=1.0, **kwargs)
    x = torch.randn(1, *shape, dtype=kspace.dtype)
    torch.testing.assert_close(op.H(op(x)), x / 1.01)
    with pytest.raises(ValueError, match="positive operator scale"):
        get_subspace_linop(ksp=kspace, max_eig=-1.0, **kwargs)
    with pytest.raises(ValueError, match="nonzero norm"):
        get_subspace_linop(ksp=torch.zeros_like(kspace), max_eig=1.0, **kwargs)


def test_unit_rhs_uses_high_precision_and_keeps_kspace_unchanged():
    from mrf_unroll._core.encoding import unit_rhs

    rng = torch.Generator().manual_seed(42)
    samples = torch.randn(1025, 2048, generator=rng, dtype=torch.complex64).T
    weights = torch.linspace(0, 1, 1025)
    before = samples.clone()
    result = unit_rhs(samples, weights)
    reference = samples.cdouble() * weights.double()
    reference /= torch.linalg.vector_norm(reference)
    assert torch.linalg.vector_norm(result.cdouble() - reference) < 2e-7
    torch.testing.assert_close(samples, before)


@pytest.mark.parametrize("use_double", [True, False])
def test_tiling_preserves_forward_and_adjoint_with_uneven_tiles(use_double):
    torch.manual_seed(42)
    shape = (4, 5, 6)
    args = dict(
        trj=torch.randint(-3, 4, (7, 2, 10, 3)),
        mps=torch.randn(3, *shape, dtype=torch.complex64),
        phi=torch.randn(5, 7, dtype=torch.complex64),
        ksp=torch.randn(3, 7, 2, 10, dtype=torch.complex64),
        dcf=torch.rand(7, 2, 10),
        grid_oversamp=1.5,
        num_segments=3,
        b0_map=torch.randn(*shape) * 60,
        max_eig=1.0,
        image_batch_chunk=1,
        kappa=1.0,
        dt_s=4e-6,
        eq_matrix=torch.eye(5),
    )
    ref, weighted, _ = get_subspace_linop(
        **args, batching={"B": 1}, double_precision_adjoint_sum=True
    )
    op, b, _ = get_subspace_linop(
        **args,
        batching={"B": 1, "C": 2, "A": 2},
        double_precision_adjoint_sum=use_double,
    )
    x = torch.randn(5, *shape, dtype=torch.complex64)
    y = torch.randn_like(b)
    torch.testing.assert_close(weighted, b)
    torch.testing.assert_close(op(x), ref(x))
    torch.testing.assert_close(op(x.real), ref(x.real))
    torch.testing.assert_close(op.H(y), ref.H(y))
    torch.testing.assert_close(op.H(op(x)), ref.H(ref(x)))


def test_segmented_subspace_matches_explicit_encoding_matrix():
    torch.manual_seed(42)
    shape = (3, 4, 6)
    grid = torch.tensor([4, 6, 9])
    num_tr, readout, width = 3, 5, 3
    k = torch.randint(-3, 4, (num_tr, 1, readout, 3))
    coils = torch.randn(2, *shape, dtype=torch.complex64)
    phi = torch.randn(2, num_tr, dtype=torch.complex64)
    field = torch.randn(*shape) * 30
    density = torch.rand(num_tr, 1, readout)
    data = torch.randn(2, num_tr, 1, readout, dtype=torch.complex64)
    dwell = 0.001
    op, weighted, _ = get_subspace_linop(
        k,
        coils,
        phi,
        data,
        density,
        grid_oversamp=1.5,
        num_segments=2,
        dt_s=dwell,
        kappa=1.0,
        image_batch_chunk=1,
        eq_matrix=torch.eye(2),
        double_precision_adjoint_sum=True,
        b0_map=field,
        max_eig=1.0,
        batching={"B": 1, "C": 1, "A": 1},
    )
    pixels = torch.stack(
        torch.meshgrid(*(torch.arange(n) - n // 2 for n in shape), indexing="ij"), -1
    ).reshape(-1, 3)
    matrix = torch.zeros(2, 2, num_tr, width, 2, pixels.shape[0], dtype=data.dtype)
    expected_data = torch.zeros(2, 2, num_tr, width, dtype=data.dtype)
    for sample in range(readout):
        segment, offset = divmod(sample, width)
        t = (segment + 0.5) * readout * dwell / 2
        b0_phase = torch.exp(2j * torch.pi * field.flatten() * t)
        fourier = torch.exp(
            -2j * torch.pi * ((k[:, 0, sample] / grid) @ pixels.float().T)
        )
        w = density[:, 0, sample].sqrt()
        matrix[segment, :, :, offset] = (
            torch.einsum(
                "cv,at,tv,v,t->ctav", coils.flatten(1), phi, fourier, b0_phase, w
            )
            / (pixels.shape[0] * 1.01) ** 0.5
        )
        expected_data[segment, :, :, offset] = data[:, :, 0, sample] * w

    torch.testing.assert_close(
        weighted.squeeze(3), expected_data / expected_data.norm()
    )
    matrix = matrix.reshape(weighted.numel(), -1)
    x = torch.randn(2, *shape, dtype=data.dtype)
    y = torch.randn_like(weighted)
    torch.testing.assert_close(
        op(x).flatten(), matrix @ x.flatten(), atol=2e-6, rtol=2e-5
    )
    torch.testing.assert_close(
        op.H(y).flatten(), matrix.mH @ y.flatten(), atol=2e-6, rtol=2e-5
    )


def test_initialization_scale_uses_wide_reduction():
    from mrf_unroll._core.encoding import compute_ahb_scale

    data = torch.ones(2**20 + 2, dtype=torch.complex64)
    data[0] = 1e4j
    adjoint = torch.ones_like(data)
    stats = {}
    scale = compute_ahb_scale(lambda x: x, data, adjoint, diagnostics=stats)
    reference = torch.linalg.vector_norm(data.cdouble()) / torch.linalg.vector_norm(
        adjoint.cdouble()
    )
    torch.testing.assert_close(scale, reference.float(), rtol=1e-7, atol=0)
    assert stats["rhs_norm"] == pytest.approx(
        torch.linalg.vector_norm(data.cdouble()).item()
    )


@pytest.mark.parametrize("value", [2e38, 1e-40])
def test_unit_rhs_extreme_finite_norm(value):
    from mrf_unroll._core.measurement import unit_rhs

    result = unit_rhs(torch.full((4,), value, dtype=torch.complex64), torch.ones(4))
    torch.testing.assert_close(result, torch.full_like(result, 0.5))
