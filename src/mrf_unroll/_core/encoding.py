from functools import partial

import torch
import torch.nn as nn
from torch import Tensor
from torchlinops import NS, Diagonal, NamedLinop, Repeat, SumReduce
from torchlinops.linops.split import split_linop

from ..models import ASSETS
from .b0 import B0Timeseg, Z_segmented, segment_helper
from .measurement import norm64, unit_rhs
from .misc import clean_cache, timed
from .nufft import GriddedNUFFT
from .sense import SENSE
from .trajectory import GRID_OVERSAMPLING, check_gridded_trajectory, oversampled_size


class TiledEncoding(NamedLinop):
    """Apply single-GPU tiles into one output buffer, including adjoint reductions."""

    def __init__(self, encoding, batch_sizes, *, double_precision_adjoint_sum=True):
        super().__init__(NS(encoding.ishape, encoding.oshape))
        self.double_precision_adjoint_sum = double_precision_adjoint_sum
        self.sizes = {dim: encoding.size(dim) for dim in encoding.dims}
        self.input_size = tuple(self.sizes[d] for d in self.ishape)
        self.output_size = tuple(self.sizes[d] for d in self.oshape)
        tiles, inputs, outputs = split_linop(encoding, batch_sizes)
        self.tiles = nn.ModuleList(tiles.flat)
        self.input_slices = list(map(tuple, inputs.flat))
        self.output_slices = list(map(tuple, outputs.flat))

    def size(self, dim):
        return self.sizes.get(dim)

    @staticmethod
    def fn(op, x, /):
        return op._apply_tiles(
            x, op.tiles, op.input_slices, op.output_slices, op.output_size
        )

    @staticmethod
    def adj_fn(op, y, /):
        return op._apply_tiles(
            y,
            (tile.H for tile in op.tiles),
            op.output_slices,
            op.input_slices,
            op.input_size,
            accumulate_double=op.double_precision_adjoint_sum,
        )

    @staticmethod
    def _apply_tiles(
        x, tiles, sources, destinations, shape, *, accumulate_double=False
    ):
        out = None
        for tile, source, destination in zip(tiles, sources, destinations):
            part = tile(x[source])
            if out is None:
                # Adjoint tiles sum over coils and time segments. Round once
                # after that sum, keeping the per-tile FFTs in their input dtype.
                dtype = part.dtype
                acc = (
                    torch.promote_types(dtype, torch.float64)
                    if accumulate_double
                    else dtype
                )
                out = part.new_zeros(shape, dtype=acc)
            out[destination].add_(part)
            del part
        return out.to(dtype)


def _apply_basis(x, matrix):
    """Rotate the coefficient axis in double precision with bounded workspace."""
    dtype = torch.promote_types(x.dtype, matrix.dtype)
    work = torch.promote_types(dtype, torch.float64)
    matrix = matrix.to(device=x.device, dtype=work)
    flat = x.flatten(1)
    out = x.new_empty((matrix.shape[0], flat.shape[1]), dtype=dtype)
    for source, target in zip(flat.split(1 << 20, 1), out.split(1 << 20, 1)):
        target.copy_(matrix @ source.to(work))
    return out.view(matrix.shape[0], *x.shape[1:])


def compute_ahb_scale(A, b, AHb, *, diagnostics=None):
    rhs_norm = norm64(b)
    predicted_norm = norm64(A(AHb))
    scale = (rhs_norm / predicted_norm).to(b.real.dtype)
    if not (scale.isfinite() & (scale > 0)).item():
        raise ValueError("Adjoint initialization requires finite, nonzero signal")
    if diagnostics is not None:
        diagnostics.update(rhs_norm=rhs_norm.item(), initialization_scale=scale.item())
    return scale


# Dim naming convention: C: coil, T: TR, R: interleave (group), K: readout,
# A: subspace coefficient, D: spatial dim, B: time segment.
def get_subspace_linop(
    trj: Tensor,  # [T R K D], already gridded, scaled by grid_oversamp
    mps: Tensor,  # [C X Y Z]
    phi: Tensor,  # [A T]
    ksp: Tensor,  # [C T R K], already gridded
    dcf: Tensor,  # [T R K]
    *,
    grid_oversamp: float,
    image_batch_chunk: int,
    max_eig: float,
    batching: dict,
    double_precision_adjoint_sum: bool,
    num_segments: int,
    kappa: float,
    b0_map: Tensor | None,
    dt_s: float,
    eq_matrix: Tensor,
):
    """Return the scaled encoding, normalized weighted data and inverse rotation."""
    im_size = mps.shape[1:]

    S = SENSE(mps, in_batch_shape=("A",))

    F = _segmented_fft(
        trj,
        im_size,
        grid_oversamp,
        image_batch_chunk,
        b0_map,
        num_segments,
        dt_s,
        ksp.dtype,
    )

    weights, _ = segment_helper(dcf, num_segments, dim=-1)
    D = Diagonal(
        weights[:, None], ioshape=("B", "C", "T", "R", "K"), broadcast_dims=["C"]
    )
    clean_cache()

    # Subspace basis
    R = SumReduce(
        ishape=("B", "A", "C", "T", "R", "K"), oshape=("B", "C", "T", "R", "K")
    )

    inverse = eq_matrix.conj().T
    eq_phi = _apply_basis(phi, inverse.T)
    uneq_f = partial(_apply_basis, matrix=inverse)
    p_weight = eq_phi[None, :, None, :, None, None]
    P = Diagonal(
        p_weight,
        ioshape=("B", "A", "C", "T", "R", "K"),
        broadcast_dims=["B", "C", "R", "K"],
    )

    density_weight = D ** (0.5 * kappa)
    A_unnorm = density_weight @ R @ P @ F @ S
    if batching:
        A_unnorm = TiledEncoding(
            A_unnorm,
            batching,
            double_precision_adjoint_sum=double_precision_adjoint_sum,
        )
    scale = torch.as_tensor(max_eig, dtype=torch.float64)
    if scale.numel() != 1 or not (scale.isfinite() & (scale > 0)).item():
        raise ValueError("Encoding requires a finite, positive operator scale")
    A = torch.rsqrt(scale * 1.01).to(ksp.real.dtype) * A_unnorm

    b, _ = segment_helper(ksp, num_segments, dim=-1)
    weight = weights[:, None].pow(0.5 * kappa)
    b = unit_rhs(b, weight)

    clean_cache()

    return A, b, uneq_f


def _segmented_fft(
    trj,
    im_size,
    grid_oversamp,
    image_batch_chunk,
    b0_map,
    num_segments,
    dt_s,
    phase_dtype,
):
    segments, padding = segment_helper(trj, num_segments, dim=-2)
    fft = GriddedNUFFT(
        segments,
        im_size,
        shared_batch_shape=("B",),
        in_batch_shape=("A", "C"),
        out_batch_shape=("T", "R", "K"),
        grid_oversamp=grid_oversamp,
        image_batch_chunk=image_batch_chunk,
        phase_dtype=phase_dtype,
    )
    if num_segments == 1:
        return fft @ Repeat({"B": 1}, fft.ishape[1:], fft.ishape, broadcast_dims=[])

    samples = trj.shape[-2]
    mask = Z_segmented(num_segments, samples + padding, samples, fft.oshape)
    times = B0Timeseg.get_segment_ts(samples, dt_s, num_segments)
    phase = B0Timeseg.from_b0_map(b0_map, times, in_batch_shape=("A", "C"))
    return mask.to(trj.device) @ fft @ phase


def build_encoding(
    gridded, trajectory, coils, b0, protocol, dcf, stages, device, model_dir=None
):
    import cupy

    from ..density import reconstruction_dcf

    matrix = tuple(coils.shape[1:])
    with timed(stages, "dcf", device):
        grid = trajectory.to(device) * GRID_OVERSAMPLING
        grid_shape = oversampled_size(matrix, GRID_OVERSAMPLING)
        check_gridded_trajectory(grid, grid_shape)
        weights, provenance = reconstruction_dcf(dcf, grid, matrix, protocol, model_dir)
        cupy.get_default_memory_pool().free_all_blocks()
    with timed(stages, "encoding", device):
        basis = torch.load(ASSETS / "phi.pt", weights_only=True)["phi"]
        rotation = torch.load(ASSETS / "ortho_Q.pt", weights_only=True)["Q"]
        n = protocol.reconstruction_coils
        samples = gridded[:n].to(device)
        segments = protocol.b0_segments if b0 is not None else 1
        operator, data, undo = get_subspace_linop(
            trj=grid,
            mps=coils[:n].to(device),
            phi=basis.to(device),
            ksp=samples,
            dcf=weights,
            grid_oversamp=GRID_OVERSAMPLING,
            image_batch_chunk=1,
            max_eig=protocol.max_eigenvalue,
            kappa=protocol.density_exponent,
            batching={"C": 1, "B": 1},
            double_precision_adjoint_sum=protocol.double_precision_adjoint_sum,
            num_segments=segments,
            b0_map=None if b0 is None else b0.to(device),
            dt_s=protocol.dwell_time_s,
            eq_matrix=rotation,
        )
        return operator, data, undo, provenance
