import torch

GRID_OVERSAMPLING = 1.5


def check_normalized_trajectory(crds):
    """Check trajectory units before rounding to grid indices."""
    low, high = torch.aminmax(crds)
    k_max = torch.maximum(-low, high).item()
    if not k_max <= 0.501:
        raise ValueError(
            f"Expected cycles/voxel (Nyquist ±0.5), got trajectory max |k|={k_max:.4g}"
        )


def scale_trajectory(crds: torch.Tensor, im_size, grad_delay: int) -> torch.Tensor:
    """Normalized crds [T R K D] -> index units [-N/2, N/2] per axis, with the
    first `grad_delay` readout points dropped. Same step for every input path."""
    check_normalized_trajectory(crds)
    if not 0 <= grad_delay < crds.shape[-2]:
        raise ValueError("Readout trim must leave at least one sample")
    return crds[..., grad_delay:, :] * crds.new_tensor(im_size)


def check_gridded_trajectory(trj_grid_scaled, im_size_os):
    """Check gridded indices fit the oversampled grid before building A."""
    axes = tuple(range(trj_grid_scaled.ndim - 1))
    lo = trj_grid_scaled.amin(dim=axes).round().tolist()
    hi = trj_grid_scaled.amax(dim=axes).round().tolist()
    for axis, (low, high, size) in enumerate(zip(lo, hi, im_size_os)):
        if not -size <= low <= high < size:
            raise ValueError(
                f"Gridded trajectory on axis {axis} spans [{low:g}, {high:g}]. "
                f"Valid indices are [{-size}, {size - 1}]."
            )


def oversampled_size(im_size, oversamp: float) -> tuple[int, ...]:
    sizes = [float(s * oversamp) for s in im_size]
    if any(not n.is_integer() or n < 1 for n in sizes):
        raise ValueError(
            f"Matrix {tuple(im_size)} must give integer grid sizes at "
            f"{oversamp:g}x oversampling. Use even image dimensions for iGROG."
        )
    return tuple(map(int, sizes))
