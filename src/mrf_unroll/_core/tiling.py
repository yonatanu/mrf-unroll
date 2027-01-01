"""Overlap-weighted inference on 3D volumes."""

from itertools import product
from typing import Callable

import torch


def tile_starts(n: int, tile: int, overlap: int) -> list[int]:
    """Start indices of the tiles of length ``tile`` that cover ``n`` voxels.

    Tiles advance by ``tile - overlap``; the last one is aligned with the end
    of the axis, so it may overlap its neighbour by more than ``overlap``.
    """
    if not 0 <= overlap < tile:
        raise ValueError(f"tile ({tile}) must be larger than overlap ({overlap})")
    if n <= tile:
        return [0]
    stride = tile - overlap
    return [*range(0, n - tile, stride), n - tile]


def blend_ramp(
    n: int, overlap: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """1D blending weight of a tile of length ``n``: (n,) of ``dtype``.

    ``min(i + 1, n - i) / overlap`` clipped at 1, so it rises linearly over the
    first ``overlap`` voxels, stays at 1, and falls over the last ``overlap``.
    Strictly positive everywhere, which keeps the normalization finite.
    """
    i = torch.arange(n, device=device, dtype=dtype)
    return (torch.minimum(i + 1, n - i) / max(overlap, 1)).clamp(max=1.0)


def tiled_apply(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    tile_size: int,
    overlap: int,
) -> torch.Tensor:
    """Apply a denoiser to overlapping tiles and blend the complex outputs."""
    spatial = tuple(x.shape[-3:])
    tile = tuple(min(tile_size, n) for n in spatial)
    if tile == spatial:
        return fn(x)

    # The 3D blend weight is separable, so each axis can be normalized on its own.
    real_dtype = torch.promote_types(x.real.dtype, torch.float32)
    axes = []
    for n, length in zip(spatial, tile):
        starts = tile_starts(n, tile_size, overlap)
        ramp = blend_ramp(length, overlap, x.device, real_dtype)
        total = ramp.new_zeros(n)
        slices = [slice(start, start + length) for start in starts]
        for region in slices:
            total[region] += ramp
        axes.append([(region, ramp / total[region]) for region in slices])

    out = None
    for (sx, wx), (sy, wy), (sz, wz) in product(*axes):
        region = (..., sx, sy, sz)
        weight = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
        tile_out = fn(x[region])
        if out is None:
            out = tile_out.new_zeros(
                (*tile_out.shape[:-3], *spatial),
                dtype=torch.promote_types(tile_out.dtype, real_dtype),
            )
        out[region].addcmul_(tile_out, weight)
        del tile_out
    return out
