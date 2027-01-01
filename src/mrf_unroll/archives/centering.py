"""Field-of-view centering for MRF archive streams."""

import numpy as np
from threadpoolctl import threadpool_limits

from .._core.misc import timed
from ..scanners import resolution_mm, scanner_info
from .backend import backend
from .compression import blocks, coil_compression_basis, project_coils


def header_shift(metadata):
    if metadata["scanner"] == "ge-1mm":
        return np.zeros(3)
    position = metadata["slice_position_mm"]
    result = np.array([-position["dSag"], position["dCor"], position["dTra"]])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Siemens slice position")
    return result


def centroid_shift(magnitude):
    """Return the shift to N/2 in one-based voxel coordinates."""
    mass = magnitude.sum(dtype=np.float64)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("No finite signal for center-of-mass estimation")
    center = []
    for axis, size in enumerate(magnitude.shape):
        other = tuple(i for i in range(magnitude.ndim) if i != axis)
        marginal = magnitude.sum(axis=other, dtype=np.float64)
        center.append(np.dot(np.arange(1, size + 1), marginal) / mass)
    return np.asarray(magnitude.shape) / 2 - center


def shift_kspace(data, trajectory, shift_mm, resolution_mm):
    """Apply the negative translation phase in place to a writable output array."""
    # Submillimeter voxels amplify phase error from millimeter offsets.
    shift = np.asarray(shift_mm, dtype=np.float64)
    if (
        shift.shape != (3,)
        or not np.isfinite(shift).all()
        or not np.isfinite(resolution_mm)
        or resolution_mm <= 0
    ):
        raise ValueError("Expected a finite XYZ shift and a positive voxel size")
    if not np.any(shift):
        return
    for index, block in blocks(data):
        coords = trajectory[index]
        angle = np.einsum("i,ikt->kt", shift, coords)
        block *= np.exp((-2j * np.pi / resolution_mm) * angle).astype(block.dtype)


def image_shift(imaging, trajectory, dcf, xp, matrix, discard):
    """Center the DCF-weighted RSS image on the acquisition grid."""
    import sigpy as sp

    if not 0 <= discard < imaging.shape[1]:
        raise ValueError("Readout discard leaves no imaging samples")
    coords = xp.ascontiguousarray(
        xp.asarray(trajectory[:, discard:].transpose(1, 2, 3, 0)) * matrix
    )
    weights = xp.asarray(dcf[discard:])
    power = xp.zeros((matrix,) * 3, dtype=xp.float64)
    for coil in imaging:
        image = sp.nufft_adjoint(
            xp.asarray(coil[discard:]) * weights, coords, oshape=power.shape
        )
        power += xp.abs(image) ** 2
    return centroid_shift(sp.to_device(xp.sqrt(power), sp.cpu_device))


def compress_and_center_arrays(scan, protocol, device, *, timings=None):
    """Compress all streams with one coil basis and apply the selected FOV shift."""
    scanner = protocol.scanner
    coils = protocol.archive.compression_coils or protocol.reconstruction_coils
    resolution = resolution_mm(scanner)
    mode = protocol.archive.centering
    # The Gram matrix benefits from GPU accumulation. Keep the much larger
    # projected streams on the host for phase shifts and scanner I/O.
    xp = backend(device)
    with timed(timings, "compression"), threadpool_limits(limits=2, user_api="blas"):
        training = scan.imaging.kspace
        if protocol.archive.compression_tr == "last":
            training = training[..., -1:]
        basis, energy = coil_compression_basis(training, coils, xp)
        arrays = {}
        for role in resolution:
            arrays[role] = project_coils(
                getattr(scan, role),
                basis,
            )
    with timed(timings, "centering"):
        shift = np.zeros(3)
        if mode == "header":
            shift = header_shift(scan.metadata)
        elif (
            mode == "center_of_mass"
            and scanner == "ge-1mm"
            and scan.calibration.kspace.shape[-1]
        ):
            # Use one complete contrast and all physical coils so the shift is
            # independent of both arm selection and the compression basis.
            cal = scan.calibration
            shift = resolution["calibration"] * image_shift(
                cal.kspace[:, :, None, ::4],
                cal.trajectory[:, :, None, ::4],
                cal.dcf[:, None, ::4],
                xp,
                scanner_info(scanner).get("calibration_matrix", 64),
                0,
            )
        elif mode == "center_of_mass":
            shift_voxels = image_shift(
                arrays["imaging"],
                scan.imaging.trajectory,
                scan.imaging.dcf,
                xp,
                protocol.sensitivity.matrix[0],
                protocol.discard_readout,
            )
            shift = shift_voxels * resolution["imaging"]
        for role, data in arrays.items():
            shift_kspace(data, getattr(scan, role).trajectory, shift, resolution[role])
    record = dict(
        shift_mm=shift.tolist(),
        retained_coil_energy=float(energy[: basis.shape[1]].sum() / energy.sum()),
    )
    return arrays, basis, record
