"""Global scaling of the density-weighted measurement."""

import torch


def norm64(x):
    """Accumulate a global L2 norm in double precision with bounded scratch."""
    dtype = torch.complex128 if x.is_complex() else torch.float64
    blocks = x.reshape(-1).split(1 << 20)
    norms = torch.stack(
        [torch.linalg.vector_norm(block, dtype=dtype) for block in blocks]
    )
    return torch.linalg.vector_norm(norms)


def unit_rhs(samples, weights):
    """Normalize the density-weighted data over all coils, segments and readouts."""
    weighted = samples.clone(memory_format=torch.contiguous_format)
    weighted.mul_(weights)
    norm = norm64(weighted)
    if not (norm.isfinite() & (norm > 0)).item():
        raise ValueError("Density-weighted k-space must have a finite, nonzero norm")
    limits = torch.finfo(weighted.real.dtype)
    if norm < limits.tiny or norm > limits.max:
        for block in weighted.view(-1).split(1 << 20):
            block.copy_(
                block.to(torch.complex128 if block.is_complex() else torch.float64)
                / norm
            )
        return weighted
    return weighted.div_(norm)
