"""Navigator-only coil calibration and density-weighted CG-SENSE reconstruction."""

import numpy as np
import sigpy as sp

from .._core.cg import conjugate_gradient
from .sensitivity import calibration_acs, estimate_espirit


def navigator_group(data, stream, discard, group, xp, edge, phase):
    k = xp.asarray(stream.trajectory[:, discard:, group].transpose(1, 2, 0), order="C")
    y = xp.asarray(data[:, discard:, group])
    if phase is not None:
        y = y * phase[None, :, None]
    return k * edge, xp.asarray(stream.dcf[discard:, group]), y


def navigator_sensitivities(data, stream, discard, xp, edge=64, phase=None):
    """Estimate one set of scanner-frame relative maps on the navigator grid."""
    grid = 24
    width = 20
    pooled = xp.zeros((len(data), grid, grid, grid), dtype=xp.complex128)
    for group in range(data.shape[2]):
        k, w, y = navigator_group(data, stream, discard, group, xp, edge, phase)
        if not bool(xp.isfinite(k).all() & xp.isfinite(w).all() & (w >= 0).all()):
            raise ValueError(
                f"Invalid navigator trajectory or density weights for group {group}"
            )
        central = xp.max(xp.abs(k), axis=-1) < grid / 2
        if not bool(central.any()):
            continue
        low = sp.nufft_adjoint(
            y[:, central] * w[central], k[central], oshape=pooled.shape
        )
        low = low.astype(xp.complex128, copy=False)
        # Align bulk phase before pooling so opposite-phase groups add coherently.
        if group:
            low *= xp.exp(1j * xp.angle(xp.vdot(low, pooled)))
        pooled += low

    acs = calibration_acs(pooled, width).astype(xp.complex64)
    peak = float(xp.abs(acs).max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("No usable central signal for navigator sensitivity maps")
    # Use a broad support so a fixed calibration mask does not clip moving anatomy.
    maps = estimate_espirit(
        acs / peak,
        xp,
        shape=(edge,) * 3,
        calib_width=width,
        kernel_size=5,
        kernel_shape="ellipsoid",
        thresh=0.045,
        crop=1.0,
        decim=2,
        power_iter=10,
    )
    if not bool(xp.any(maps)):
        raise ValueError("Empty ESPIRiT support for navigator sensitivity maps")
    return maps


def cg_navigator_images(data, stream, discard, xp, maps, steps, phase):
    """Solve one density-weighted SENSE problem per group with shared maps."""
    edge = maps.shape[-1]
    out = np.empty((edge, edge, edge, data.shape[2]), np.float32, order="F")
    conjugate = maps.conj()
    for group in range(data.shape[2]):
        k, w, y = navigator_group(data, stream, discard, group, xp, edge, phase)
        # Normalize the mean Fourier normal diagonal to one for a relative ridge.
        total_weight = w.sum(dtype=xp.float64)
        if not bool(xp.isfinite(total_weight)) or float(total_weight) <= 0:
            raise ValueError(f"Invalid navigator density weights for group {group}")
        weights = (w * (edge**3 / total_weight)).astype(w.dtype, copy=False)

        def adjoint(samples):
            coil_images = sp.nufft_adjoint(samples * weights, k, oshape=maps.shape)
            return xp.sum(conjugate * coil_images, axis=0)

        def normal(image):
            return adjoint(sp.nufft(maps * image, k)) + 1e-4 * image

        rhs = adjoint(y)
        result = conjugate_gradient(normal, rhs, max_iter=steps)
        out[..., group] = sp.to_device(xp.abs(result), sp.cpu_device)
    return out
