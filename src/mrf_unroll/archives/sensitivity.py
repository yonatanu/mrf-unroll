"""Estimate receive sensitivities from centered, compressed archive imaging data."""

import numpy as np
import sigpy as sp
from sigpy.mri import pipe_menon_dcf

from .._core.cg import conjugate_gradient
from .backend import backend


def _central_samples(imaging, trajectory, discard, config, xp):
    """Pack all acquired groups into (points, XYZ) and (coil, points)."""
    if imaging.shape[1] <= discard:
        raise ValueError("Readout discard leaves no imaging samples")
    scale = np.asarray(config.matrix, dtype=np.float32)[:, None, None]
    coords, values = [], []
    for group in range(imaging.shape[2]):
        k = trajectory[:, discard:, group] * scale
        if not np.isfinite(k).all():
            raise ValueError("Nonfinite imaging trajectory")
        keep = np.max(np.abs(k), axis=0) <= config.calibration_grid / 2
        coords.append(k[:, keep].T)
        values.append(imaging[:, discard:, group][:, keep])
    if not any(len(k) for k in coords):
        raise ValueError("No imaging samples inside the calibration grid")
    k = xp.asarray(np.ascontiguousarray(np.concatenate(coords)))
    y = xp.asarray(np.ascontiguousarray(np.concatenate(values, axis=1)))
    if not bool(xp.isfinite(y).all()):
        raise ValueError("Nonfinite central imaging samples")
    return k, y


def _calibration_block(k, y, config):
    """Solve the DCF-weighted coil problem on a small grid, then extract its ACS."""
    device = sp.get_device(k)
    xp = device.xp
    grid = (config.calibration_grid,) * 3
    weights = pipe_menon_dcf(
        k,
        img_shape=grid,
        device=device,
        max_iter=config.dcf_iterations,
        show_pbar=False,
    )
    peak = weights.max()
    if not bool(xp.isfinite(weights).all()) or float(peak) <= 0:
        raise ValueError("Invalid density weights for central imaging samples")
    weights /= peak

    rhs = sp.nufft_adjoint(weights * y, k, oshape=(len(y), *grid))
    if config.imaging_coil_cg_iterations == 0:
        return calibration_acs(rhs, config.calib_width)
    normal = weighted_nufft_normal(k, weights, ridge=config.cg_ridge)
    image = conjugate_gradient(normal, rhs, max_iter=config.imaging_coil_cg_iterations)
    return calibration_acs(image, config.calib_width)


def sensitivity_arrays(imaging, protocol, device):
    """Return the XYZC receive map and the number of calibration samples."""
    config = protocol.sensitivity
    xp = backend(device)
    k, y = _central_samples(
        imaging.kspace, imaging.trajectory, protocol.discard_readout, config, xp
    )
    samples = len(k)
    # SigPy derives the DCF dtype from k. Stabilize the coil solve before
    # rounding the small ACS so ESPIRiT stays at the original precision.
    k = k.astype(xp.float64, copy=False)
    acs = _calibration_block(k, y, config).astype(y.dtype, copy=False)
    del k, y
    maps = estimate_espirit(
        acs,
        xp,
        shape=config.matrix,
        calib_width=config.calib_width,
        kernel_size=config.kernel_size,
        kernel_shape=config.kernel_shape,
        thresh=config.thresh,
        crop=config.crop,
        decim=config.decim,
        power_iter=config.power_iter,
    )
    if not bool(xp.any(maps)):
        raise ValueError("ESPIRiT support is empty for these calibration settings")
    sens = sp.to_device(maps.transpose(1, 2, 3, 0), sp.cpu_device)
    return sens, samples


def weighted_nufft_normal(coords, weights, *, ridge):
    """Build the operator x ↦ Fᴴ W F x + ridge x on the supplied trajectory."""

    def apply(image):
        samples = weights * sp.nufft(image, coords)
        return sp.nufft_adjoint(samples, coords, oshape=image.shape) + ridge * image

    return apply


def calibration_acs(coil_images, width):
    """Extract a centered Cartesian calibration block from coil-first XYZ images."""
    return sp.resize(
        sp.fft(coil_images, axes=(1, 2, 3)), (len(coil_images),) + (width,) * 3
    )


def estimate_espirit(acs, xp, **settings):
    """Preserve virtual-coil order, including a zero first reference channel."""
    try:
        from mrinufft.extras.smaps import cartesian_espirit
    except ImportError as error:
        raise ImportError(
            "Install mrf-unroll[sensitivity] for archive ESPIRiT"
        ) from error

    energy = xp.sum(xp.abs(acs) ** 2, axis=(1, 2, 3), dtype=xp.float64)
    if not bool(xp.isfinite(energy).all()) or float(energy.max()) <= 0:
        raise ValueError("No finite nonzero coil signal in the calibration block")

    # Retry with a nonzero phase reference if channel zero fails.
    if float(energy[0]) > 0:
        maps = cartesian_espirit(acs, **settings)
        if bool(xp.isfinite(maps).all()):
            return maps
        del maps
    if len(acs) > 1 and float(energy[1:].max()) > 0:
        ref = int(energy[1:].argmax()) + 1
        order = np.arange(len(acs))
        order[[0, ref]] = [ref, 0]
        maps = cartesian_espirit(acs[order], **settings)
        if bool(xp.isfinite(maps).all()):
            maps[[0, ref]] = maps[[ref, 0]]
            return maps
    raise ValueError(
        "MRI-NUFFT returned nonfinite maps with available phase references"
    )
