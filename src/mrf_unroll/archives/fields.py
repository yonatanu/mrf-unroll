"""Measured B0 (Hz) and relative B1 on the acquisition's imaging grid."""

import numpy as np
import sigpy as sp
from scipy.ndimage import distance_transform_edt, median_filter

from .._core.cg import conjugate_gradient
from ..scanners import resolution_mm, scanner_info
from .backend import backend
from .sensitivity import calibration_acs, estimate_espirit, weighted_nufft_normal

COIL_CG_RIDGE = 1e-4
# The cutoff acts on singular values. Its square is the relative energy cutoff.
FIELD_ESPIRIT = dict(
    calib_width=24,
    kernel_size=6,
    kernel_shape="rect",
    thresh=0.001**0.5,
    crop=0.2,
    decim=1,
    power_iter=30,
)


def _receive_maps(pooled, coords, weights, iterations):
    """Estimate one receive direction per voxel from all calibration contrasts."""
    xp = sp.get_device(pooled).xp
    if iterations:
        # The four echoes share coordinates. Their normal operators add exactly.
        peak = weights.max()
        rhs = pooled / peak
        normal = weighted_nufft_normal(coords, weights / peak, ridge=COIL_CG_RIDGE)
        pooled = conjugate_gradient(normal, rhs, max_iter=iterations)
    acs = calibration_acs(pooled, FIELD_ESPIRIT["calib_width"]).astype(
        xp.complex64, copy=False
    )
    maps = estimate_espirit(acs, xp, shape=pooled.shape[1:], **FIELD_ESPIRIT)
    if not bool(xp.any(maps)):
        raise ValueError("No usable receive sensitivities in calibration data")
    return maps


def _contrast_images(
    data, trajectory, dcf, dwell, refine, field_map_coil_cg_iterations, xp, grid
):
    """Grid all four echoes together on their shared spiral trajectories."""
    coils, samples, trs = data.shape
    arms = trs // 4
    # SigPy uses cycles per FOV. Convert from cycles per paired calibration voxel.
    coords = xp.ascontiguousarray(
        xp.asarray(trajectory[:, :, ::4].transpose(1, 2, 0)) * grid
    )
    weights = xp.asarray(dcf).reshape(samples, arms, 4)
    weighted = (xp.asarray(data).reshape(coils, samples, arms, 4) * weights).transpose(
        3, 0, 1, 2
    )
    weighted = xp.ascontiguousarray(weighted)
    shape = (4, coils, grid, grid, grid)

    def adjoint(echoes):
        # Promote before gridding so repeated samples accumulate in double precision.
        return sp.nufft_adjoint(
            echoes.astype(xp.complex128, copy=False), coords, oshape=shape
        )

    zero = adjoint(weighted)
    maps = _receive_maps(
        zero.sum(axis=0), coords, weights.sum(axis=-1), field_map_coil_cg_iterations
    ).conj()
    frequencies = np.arange(-200, 201, 100) if refine else np.array([0])
    times = xp.arange(samples) * dwell
    images = xp.empty((len(frequencies), 4, grid, grid, grid), xp.complex128)
    for i, frequency in enumerate(frequencies):
        if frequency:
            phase = xp.exp(2j * np.pi * float(frequency) * times).astype(xp.complex64)
            echoes = adjoint(weighted * phase[:, None])
        else:
            echoes = zero
        images[i] = xp.sum(echoes * maps, axis=1, dtype=xp.complex128)
    return frequencies, sp.to_device(images, sp.cpu_device)


def _phase_maps(images, config):
    def phase_difference(first, second):
        product = np.multiply(first, second.conj(), dtype=np.complex128)
        return np.where(
            np.isfinite(product) & (product != 0), np.angle(product), np.nan
        )

    echo_phase = phase_difference(images[0], images[2])
    bs_phase = phase_difference(images[1], images[3])
    b0 = -echo_phase / (2 * np.pi * config["echo_spacing_s"])
    b1 = np.sqrt(config["b1_phase_factor"] * np.abs(bs_phase))
    b0 = np.where(np.isfinite(b0), b0, config["invalid_b0_hz"])
    missing = ~np.isfinite(b1)
    if missing.all():
        raise ValueError("No valid Bloch-Siegert phase measurements")
    if missing.any():
        nearest = distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        b1[missing] = b1[tuple(nearest[:, missing])]
    b0 = median_filter(b0, 3, mode="reflect")
    b1 = median_filter(b1, 5, mode="reflect")
    return b0, b1


def _field_maps(images, frequencies, dwell, samples, config):
    n = config["refinement_iterations"]
    b0, b1 = _phase_maps(images[len(frequencies) // 2], config)
    if n:
        times = np.arange(samples) * dwell
        lookup = np.linspace(-200, 200, 4001)
        basis = np.exp(2j * np.pi * times[:, None] * frequencies)
        targets = np.exp(2j * np.pi * times[:, None] * lookup)
        coef = np.linalg.pinv(basis) @ targets
        for _ in range(n):
            indices = np.rint((np.clip(-b0, -200, 200) + 200) / 0.1).astype(int)
            focused = np.zeros_like(images[0], dtype=np.complex128)
            for row, contrasts in zip(coef, images):
                focused += row[indices] * contrasts
            b0, b1 = _phase_maps(focused, config)
    return b0, b1


def _imaging_grid(field, size, voxel_mm, calibration_voxel_mm):
    """Sample the calibration field at physical image voxel centers.

    Centered FFTs place the origin at index n // 2. Clamp outside the sampled
    calibration extent (the final two planes on each 0.5 mm axis).
    """
    field = np.asarray(field, dtype=np.float64)
    grid = field.shape[0]
    x = grid // 2 + (np.arange(size) - size // 2) * voxel_mm / calibration_voxel_mm
    x = x.clip(0, grid - 1)
    left = np.minimum(np.floor(x), grid - 2).astype(int)
    t = x - left
    weights = np.array(
        [
            -0.5 * t * (1 - t) ** 2,
            1 - 2.5 * t**2 + 1.5 * t**3,
            0.5 * t + 2 * t**2 - 1.5 * t**3,
            -0.5 * t**2 * (1 - t),
        ],
        dtype=np.float64,
    )
    for axis in (2, 1, 0):
        source = np.moveaxis(field, axis, 0)
        # Extend the grid by quadratic extrapolation.
        indices = left
        if left[0] == 0 or left[-1] + 2 >= grid:
            lo = 3 * (source[0] - source[1]) + source[2]
            hi = 3 * (source[-1] - source[-2]) + source[-3]
            source = np.concatenate((lo[None], source, hi[None]))
            indices = left + 1
        # Evaluate four-plane stencils without materializing a 440³ float64
        # volume. Round once when writing the final, contiguous XYZ grid.
        dtype = np.float32 if axis == 0 else np.float64
        target = np.empty((size, *source.shape[1:]), dtype=dtype)
        for i, j in enumerate(indices):
            target[i] = np.einsum("i,ijk->jk", weights[:, i], source[j - 1 : j + 3])
        field = np.moveaxis(target, 0, axis)
    return field


def _validate_calibration(stream):
    data = stream.kspace
    if not stream.dcf.shape[-1]:
        raise ValueError("Archive has no eligible B0/B1 calibration TRs")
    if (
        data.shape[-1] % 4
        or not np.isfinite(data).all()
        or not all(np.any(data[..., echo::4]) for echo in range(4))
        or not np.isfinite(stream.trajectory).all()
        or not np.isfinite(stream.dcf).all()
        or np.min(stream.dcf) < 0
        or not np.any(stream.dcf)
    ):
        raise ValueError("Invalid four-contrast calibration data or trajectory")
    arms = stream.trajectory.reshape(3, data.shape[1], -1, 4)
    if not np.all(arms == arms[..., :1]):
        raise ValueError("Calibration contrasts must share a trajectory per quartet")


def field_arrays(calibration, protocol, device):
    """Return measured B0 and B1 on the imaging grid and the effective settings."""
    settings = protocol.archive
    matrix = protocol.sensitivity.matrix
    sequence = scanner_info(protocol.scanner)
    voxel_mm = sequence["imaging_voxel_mm"]
    grid_voxel_mm = resolution_mm(protocol.scanner)["calibration"]
    config = sequence["field_mapping"].copy()
    grid = sequence.get("calibration_matrix", 64)
    field_map_coil_cg_iterations = settings.field_map_coil_cg_iterations
    config["refinement_iterations"] = settings.refinement_iterations
    if settings.b1_phase_factor is not None:
        config["b1_phase_factor"] = settings.b1_phase_factor
    if config["refinement_iterations"]:
        # Use zero off-resonance for invalid voxels during refinement.
        config["invalid_b0_hz"] = 0.0
    _validate_calibration(calibration)
    dwell = settings.calibration_dwell_time_s or protocol.dwell_time_s
    xp = backend(device)
    data = calibration.kspace
    frequencies, images = _contrast_images(
        data,
        calibration.trajectory,
        calibration.dcf,
        dwell,
        config["refinement_iterations"],
        field_map_coil_cg_iterations,
        xp,
        grid,
    )
    fields = _field_maps(images, frequencies, dwell, data.shape[1], config)
    record = dict(field_mapping=config, calibration_dwell_time_s=dwell)
    return (
        tuple(
            _imaging_grid(field, matrix[0], voxel_mm, grid_voxel_mm) for field in fields
        ),
        record,
    )
