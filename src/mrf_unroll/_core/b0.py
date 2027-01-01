from math import pi
from typing import Tuple

import torch
import torch.nn as nn
from torchlinops import NS, Diagonal, NamedLinop, get_nd_shape
from torchlinops.utils import end_pad_with_zeros


class B0Timeseg(NamedLinop):
    def __init__(
        self,
        phase_map: torch.Tensor,
        im_size: Tuple,
        in_batch_shape: Tuple,
    ):
        """Apply a phase map with singleton axes for the input batch dimensions."""
        self.im_size = im_size
        self.D = len(self.im_size)
        out_batch_shape = ("B",) + in_batch_shape
        ishape = in_batch_shape + get_nd_shape(len(self.im_size))
        oshape = out_batch_shape + get_nd_shape(len(self.im_size))
        super().__init__(NS(ishape, oshape))
        self._shape.in_batch_shape = in_batch_shape
        self._shape.out_batch_shape = out_batch_shape
        self.phase_map = nn.Parameter(phase_map, requires_grad=False)

    @property
    def in_batch_shape(self):
        return self._shape.in_batch_shape

    @property
    def out_batch_shape(self):
        return self._shape.out_batch_shape

    @classmethod
    def from_b0_map(
        cls,
        b0_map: torch.Tensor,
        ts: torch.Tensor,
        in_batch_shape: Tuple,
    ):
        """
        b0_map : torch.Tensor
            Shape [Nx Ny [Nz]] Off-resonance map in units of Hz
        ts : torch.Tensor
            1D tensor of representative times, one per segment
        """
        im_size = b0_map.shape
        # Compute each phase in double precision, one segment at a time.
        dtype = torch.complex128 if b0_map.dtype == torch.float64 else torch.complex64
        phase_map = torch.empty((len(ts), *im_size), device=b0_map.device, dtype=dtype)
        radians_per_hz = ts.to(device=b0_map.device, dtype=torch.float64) * (2 * pi)
        field = b0_map.double()
        for segment, factor in zip(phase_map, radians_per_hz):
            angle = field * factor
            segment.real.copy_(angle.cos())
            segment.imag.copy_(angle.sin())
        phase_map = phase_map.view(len(ts), *(1,) * len(in_batch_shape), *im_size)
        return cls(phase_map, im_size, in_batch_shape)

    @staticmethod
    def get_segment_ts(nro: int, dt: float, nseg: int):
        """Representative time per segment for an nro-point readout sampled at dt."""
        tseg = dt * float(nro) / nseg
        t0 = tseg / 2
        segment_ts = [t0 + tseg * i for i in range(nseg)]
        return torch.tensor(segment_ts, dtype=torch.float64)

    @staticmethod
    def fn(linop, x, /):
        return x[None, ...] * linop.phase_map

    @staticmethod
    def adj_fn(linop, y, /):
        return torch.sum(y * linop.phase_map.conj(), dim=0)

    @staticmethod
    def split(linop, tile):
        spatial = tuple(tile.get(dim, slice(None)) for dim in linop.oshape[-linop.D :])
        phase = linop.phase_map[(tile.get(linop.oshape[0], slice(None)), ..., *spatial)]
        return B0Timeseg(phase, phase.shape[-linop.D :], linop.in_batch_shape)

    def size(self, dim):
        if dim == self.oshape[0]:
            return self.phase_map.shape[0]
        spatial = self.oshape[-self.D :]
        return self.im_size[spatial.index(dim)] if dim in spatial else None


def segment_helper(t, num_segments, dim):
    """Split the readout into equal-width segments, padding the tail with zeros."""
    length = t.size(dim)
    dim %= t.ndim
    if not 1 <= num_segments <= length:
        raise ValueError("Segment count must be between one and the readout length")
    width = (length + num_segments - 1) // num_segments
    padding = num_segments * width - length
    if padding:
        t = end_pad_with_zeros(t, dim, padding)
    return t.unflatten(dim, (num_segments, width)).movedim(dim, 0), padding


def Z_segmented(num_segments, num_readout_extra, num_readout, ioshape):
    """Diagonal linop that zeros the zero-padded tail of the last segment.

    Keeps all named dims from ioshape so downstream size() logic can still
    infer dims like A/C/T/R in normal-operator construction; broadcasts across
    the middle dims.
    """
    zero_out = torch.ones(num_readout_extra)
    zero_out[num_readout:] = 0.0

    n_middle = len(ioshape) - 2
    zero_out = zero_out.reshape(num_segments, -1)
    zero_out = zero_out.reshape(
        (num_segments,) + (1,) * n_middle + (zero_out.shape[-1],)
    )
    Z = Diagonal(
        zero_out,
        ioshape=ioshape,
        broadcast_dims=list(ioshape[1:-1]),
    )
    return Z
