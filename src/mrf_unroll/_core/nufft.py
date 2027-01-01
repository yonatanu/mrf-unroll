from copy import copy
from math import pi, prod

import torch
import torch.nn.functional as F
from torchlinops import NS, NamedLinop, get_nd_shape
from torchlinops.functional._index.index import multi_grid
from torchlinops.functional._index.index import ravel as flatten_indices


def make_oversampled_pad(im_size, oversamp_factor):
    """Pad so index n // 2 lands at the center of the oversampled FFT grid."""
    pad = []
    for n in reversed(im_size):
        width = round(n * oversamp_factor)
        left = width // 2 - n // 2
        pad.extend((left, width - n - left))
    return pad


def ravel(x: torch.Tensor, shape: tuple[int, ...], dim: int) -> torch.Tensor:
    """Flat (raveled) index from multi-dimensional indices.

    Negative indices are wrapped modulo the corresponding shape.
    """
    # Promote before computing strides so narrow coordinate types cannot wrap.
    if dim != -1 and dim != x.ndim - 1:
        x = x.movedim(dim, -1)

    if x.size(-1) != len(shape):
        raise ValueError(
            f"Coordinate rank {x.size(-1)} disagrees with grid rank {len(shape)}"
        )

    if x.is_floating_point() or x.is_complex() or x.dtype == torch.bool:
        raise TypeError("Grid indices must be integers")
    if prod(shape) >= 2**31:
        x = x.long()
    elif x.dtype != torch.int64:
        x = x.int()
    return flatten_indices(x, shape, dim=-1)


def centering_phase(indices, grid_shape, dtype):
    """Fourier phase for shifting each padded image axis by -floor(N/2)."""
    parity = indices.sum(dim=-1, dtype=torch.int32).remainder_(2)
    sign = (1 - 2 * parity).to(torch.int8)
    if all(n % 2 == 0 for n in grid_shape):
        return sign

    # On odd axes the half-grid sign has a residual exp(-i*pi*k/N).
    dtype = torch.promote_types(dtype, torch.complex64)
    phase = sign.to(dtype)
    for axis, n in enumerate(grid_shape):
        if n % 2:
            angle = torch.arange(2 * n, dtype=torch.float64, device=indices.device)
            angle.mul_(-pi / n)
            ramp = torch.polar(torch.ones_like(angle), angle).to(dtype)
            phase.mul_(ramp[indices[..., axis].long().remainder(2 * n)])
    return phase


class GriddedNUFFT(NamedLinop):
    """FFT and integer-index sampling on an oversampled grid."""

    def __init__(
        self,
        trj,
        im_size,
        shared_batch_shape=(),
        in_batch_shape=("...",),
        out_batch_shape=("...",),
        *,
        grid_oversamp=1.0,
        image_batch_chunk=None,
        phase_dtype=torch.complex128,
    ):
        image_dims = get_nd_shape(len(im_size))
        shape = (
            NS(shared_batch_shape, shared_batch_shape=shared_batch_shape)
            + NS(in_batch_shape, in_batch_shape=in_batch_shape)
            + NS(
                image_dims,
                out_batch_shape,
                im_shape=image_dims,
                out_batch_shape=out_batch_shape,
            )
        )
        super().__init__(shape)
        self.im_size = im_size
        self.nS = len(shared_batch_shape)
        self.nD = len(im_size)
        self.nK = trj.ndim - self.nS - 1
        self.fft_dim = tuple(range(-self.nD, 0))
        indices = trj.round().int() if trj.is_floating_point() else trj
        if not grid_oversamp >= 1:
            raise ValueError("Grid oversampling factor must be at least one")
        self.grid_oversamp = grid_oversamp
        self.image_batch_chunk = image_batch_chunk
        if self.grid_oversamp > 1:
            self.pad = make_oversampled_pad(self.im_size, self.grid_oversamp)
            self.gridded_im_size = tuple(
                round(i * self.grid_oversamp) for i in self.im_size
            )
        else:
            self.pad = None
            self.gridded_im_size = im_size
        self.fft_scale = (prod(self.gridded_im_size) / prod(self.im_size)) ** 0.5

        self.register_buffer("indices", ravel(indices, self.gridded_im_size, -1))
        self.register_buffer(
            "phase", centering_phase(indices, self.gridded_im_size, phase_dtype)
        )

    @staticmethod
    def split(linop, tile):
        for dim, n in zip(linop.im_shape, linop.im_size):
            if dim in tile and tile[dim].indices(n) != (0, n, 1):
                raise ValueError(f"Cannot split Fourier image axis {dim}")
        dims = linop.shared_batch_shape + linop.out_batch_shape
        slices = tuple(tile.get(dim, slice(None)) for dim in dims)
        part = copy(linop)
        part.indices = linop.indices[slices]
        part.phase = linop.phase[slices]
        return part

    def size(self, dim):
        dims = self.shared_batch_shape + self.out_batch_shape
        if dim in dims:
            return self.indices.shape[dims.index(dim)]
        return self.im_size[self.im_shape.index(dim)] if dim in self.im_shape else None

    @property
    def im_shape(self):
        return self._shape.im_shape

    @property
    def shared_batch_shape(self):
        return self._shape.shared_batch_shape

    @property
    def in_batch_shape(self):
        return self._shape.in_batch_shape

    @property
    def out_batch_shape(self):
        return self._shape.out_batch_shape

    @staticmethod
    def fn(linop, x, /):
        """
        x: [[S...] N... Nx Ny [Nz]]
        trj: [[S...] K... D] integer-valued index tensor
        output: [[S...] N... K...]
        """
        n_image_batch_dims = x.dim() - linop.nS - linop.nD
        return linop._in_chunks(linop._fn_whole, linop, x, n_image_batch_dims)

    @staticmethod
    def _in_chunks(whole_fn, linop, x, n_image_batch_dims: int):
        """``whole_fn`` along the first image batch dim, in chunks of
        ``linop.image_batch_chunk``, or in one pass when none is set."""
        chunk = linop.image_batch_chunk
        batch_dim = linop.nS  # first of [N...], right after the shared dims
        if not chunk or n_image_batch_dims == 0 or x.shape[batch_dim] <= chunk:
            return whole_fn(linop, x)
        output = None
        start = 0
        for x_part in x.split(chunk, dim=batch_dim):
            part = whole_fn(linop, x_part)
            if output is None:
                shape = list(part.shape)
                shape[batch_dim] = x.shape[batch_dim]
                output = part.new_empty(shape)
            output.narrow(batch_dim, start, part.shape[batch_dim]).copy_(part)
            start += part.shape[batch_dim]
            del part
        return output

    def _sample_shape(self):
        if prod(self.indices.shape[: self.nS]) != 1:
            raise ValueError("Split the encoding into one time segment per FFT tile")
        return self.indices.shape[self.nS :]

    def _apply_phase(self, samples, *, adjoint=False):
        phase = self.phase.conj() if adjoint else self.phase
        if phase.is_complex():
            phase = phase.to(torch.promote_types(samples.dtype, torch.complex64))
        batch_dims = samples.ndim - self.indices.ndim
        shape = (
            *self.indices.shape[: self.nS],
            *(1,) * batch_dims,
            *self.indices.shape[self.nS :],
        )
        return samples * phase.view(shape)

    @staticmethod
    def _fn_whole(linop, x):
        if linop.pad is not None:
            x = F.pad(x, linop.pad)
        grid = torch.fft.fftn(x, dim=linop.fft_dim, norm="ortho").flatten(-linop.nD)
        indices = linop.indices
        samples = linop._sample_shape()
        out = grid.index_select(-1, indices.flatten()).unflatten(-1, samples)
        return linop._apply_phase(out) * linop.fft_scale

    @staticmethod
    def adj_fn(linop, y, /):
        batch_dims = y.ndim - linop.nS - linop.nK
        return linop._in_chunks(linop._adj_fn_whole, linop, y, batch_dims)

    @staticmethod
    def _adj_fn_whole(linop, y):
        values = linop._apply_phase(y, adjoint=True)
        indices = linop.indices
        samples = linop._sample_shape()
        grid = multi_grid(
            values, indices.reshape(samples), linop.gridded_im_size, raveled=True
        )
        x = torch.fft.ifftn(grid, dim=linop.fft_dim, norm="ortho")
        del grid
        if linop.pad is not None:
            crop = tuple(
                slice(left, left + n)
                for left, n in zip(linop.pad[-2::-2], linop.im_size)
            )
            x = x[(..., *crop)]
        return x * linop.fft_scale
