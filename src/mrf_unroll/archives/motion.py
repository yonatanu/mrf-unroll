"""Estimate and correct archive motion from trailing group navigators."""

import shutil
import subprocess
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .._core.misc import timed
from .._warnings import AcquisitionWarning
from ..errors import SetupError
from ..sampling import interleaved_indices
from ..scanners import resolution_mm, scanner_info

MIN_NAVIGATOR_TRS = 16


def correct_archive_motion(paired, protocol, xp, device, stages):
    """Correct imaging samples in place and return the motion record and trajectory."""
    settings = protocol.archive
    if settings.motion == "none":
        return dict(method="none"), None

    navigator = paired.navigator.kspace
    navigator_trs = navigator.shape[-1]
    if navigator_trs < MIN_NAVIGATOR_TRS:
        warnings.warn(
            f"Skipping {settings.motion} motion correction: acquired {navigator_trs} "
            f"navigator TRs per group, need at least {MIN_NAVIGATOR_TRS}. "
            "Continuing reconstruction without motion correction.",
            category=AcquisitionWarning,
        )
        return (
            dict(
                method="none",
                requested_method=settings.motion,
                reason="insufficient_navigator_trs",
                navigator_trs=navigator_trs,
            ),
            None,
        )

    with timed(stages, "motion_correction", device):
        edge = scanner_info(protocol.scanner).get("navigator_matrix", 64)
        images = navigator_images(
            navigator,
            paired.navigator,
            protocol.discard_readout,
            xp,
            method=settings.navigator_recon,
            cg_steps=settings.navigator_cg_steps,
            edge=edge,
            cycles_per_sample=settings.navigator_frequency_hz * protocol.dwell_time_s,
        )
        resolution = resolution_mm(protocol.scanner)
        matrices, method = _register_navigators(
            images, resolution["navigator"], settings.motion
        )
        del images

        record = dict(
            method=method,
            motion_interpolation=settings.motion_interpolation,
            navigator_recon=settings.navigator_recon,
            navigator_matrix=edge,
            navigator_frequency_hz=settings.navigator_frequency_hz,
            reference_group=0,
            reference_to_group_xyz_mm=matrices.tolist(),
            navigator_trs=navigator_trs,
        )
        if method != settings.motion:
            record.update(requested_method=settings.motion, reason="afni_unavailable")
        if settings.navigator_recon == "cg":
            record["navigator_cg_steps"] = settings.navigator_cg_steps
        imaging = paired.imaging.kspace
        poses = matrices
        if settings.motion_interpolation == "linear":
            ticks = paired.metadata.get("readout_time_ticks")
            poses = interpolate_imaging_poses(
                matrices, imaging.shape[-1], navigator_trs, ticks
            )
            record["timing_source"] = (
                "readout_time_ticks" if ticks is not None else "uniform_tr_index"
            )
            record["imaging_trs"] = imaging.shape[-1]
        if len(poses) != imaging.shape[2]:
            # Interpolate on the acquisition clock before interleaving the arms.
            arm, tr = interleaved_indices(
                *imaging.shape[2:], paired.metadata["arm_stride"]
            )
            poses = poses[arm, tr] if poses.ndim == 4 else poses[arm]
        corrected = correct_imaging(
            imaging,
            paired.imaging.trajectory,
            poses,
            resolution["imaging"],
            xp,
        )
    return record, corrected


def navigator_images(
    data,
    stream,
    discard,
    xp,
    *,
    method="rss",
    cg_steps=2,
    edge=64,
    cycles_per_sample=0.0,
):
    """Reconstruct one magnitude navigator per group using RSS or CG-SENSE."""
    import sigpy as sp

    from .navigator_sense import navigator_group

    coils, samples, groups, trs = data.shape
    if trs < MIN_NAVIGATOR_TRS:
        raise ValueError(
            f"Need at least {MIN_NAVIGATOR_TRS} navigator TRs per group, received {trs}"
        )
    if not 0 <= discard < samples:
        raise ValueError("Navigator readout discard leaves no samples")
    if stream.trajectory.shape != (3, samples, groups, trs) or stream.dcf.shape != (
        samples,
        groups,
        trs,
    ):
        raise ValueError("Navigator data and paired coordinates/DCF disagree")
    phase = None
    if cycles_per_sample:
        # The phase origin is the first ADC sample, before trimming.
        phase = xp.exp(2j * np.pi * cycles_per_sample * xp.arange(discard, samples))
        phase = phase.astype(xp.complex64)
    if method == "cg":
        from .navigator_sense import cg_navigator_images, navigator_sensitivities

        if type(cg_steps) is not int or cg_steps < 1:
            raise ValueError("Navigator CG steps must be a positive integer")
        maps = navigator_sensitivities(data, stream, discard, xp, edge, phase)
        return cg_navigator_images(data, stream, discard, xp, maps, cg_steps, phase)
    if method != "rss":
        raise ValueError(f"Unknown navigator reconstruction {method!r}")

    images = np.empty((edge, edge, edge, groups), dtype=np.float32, order="F")
    for g in range(groups):
        k, w, y = navigator_group(data, stream, discard, g, xp, edge, phase)
        coil_images = sp.nufft_adjoint(
            (y * w).astype(xp.complex128, copy=False),
            k,
            oshape=(coils, edge, edge, edge),
        )
        power = xp.sum(xp.abs(coil_images) ** 2, axis=0, dtype=xp.float64)
        magnitude = xp.sqrt(power).astype(xp.float32)
        images[..., g] = sp.to_device(magnitude, sp.cpu_device)
    return images


def register_navigators(images, voxel_mm, backend="afni"):
    """Return base-to-input rigid matrices in native XYZ mm about the FFT origin."""
    matrices, _ = _register_navigators(images, voxel_mm, backend)
    return matrices


def _register_navigators(images, voxel_mm, backend):
    """Return the rigid transforms and the backend used for the archive record."""
    if backend not in ("afni", "simpleitk"):
        raise ValueError(f"Unknown navigator registration backend {backend!r}")
    if images.ndim != 4 or min(images.shape) < 1 or not np.isfinite(images).all():
        raise ValueError("Expected finite 4D navigator images")
    if np.any(np.ptp(images, axis=(0, 1, 2)) <= 0):
        raise ValueError("Each navigator must contain spatial contrast")
    if not np.isfinite(voxel_mm) or voxel_mm <= 0:
        raise ValueError("Navigator voxel spacing must be positive")
    groups = images.shape[-1]
    if groups == 1:
        return np.eye(4)[None], backend
    exe = shutil.which("3dvolreg") if backend == "afni" else None
    if exe is not None:
        matrices = _register_afni(images, voxel_mm, exe)
    else:
        if backend == "afni":
            warnings.warn(
                "AFNI 3dvolreg was not found on PATH. Using SimpleITK for "
                "navigator registration.",
                AcquisitionWarning,
                stacklevel=2,
            )
            backend = "simpleitk"
        matrices = _register_simpleitk(images, voxel_mm)
    rotation = matrices[:, :3, :3]
    if not (
        np.isfinite(matrices).all()
        and np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=2e-4)
        and np.allclose(np.linalg.det(rotation), 1, atol=2e-4)
    ):
        raise ValueError(f"{backend} returned an invalid rigid transform")
    return matrices @ np.linalg.inv(matrices[0]), backend


def _register_afni(images, voxel_mm, exe):
    import nibabel as nib

    groups = images.shape[-1]
    affine = np.diag([voxel_mm] * 3 + [1.0])
    affine[:3, 3] = -(np.array(images.shape[:3]) // 2) * voxel_mm
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        nib.save(nib.Nifti1Image(images, affine), folder / "navigator.nii")
        cmd = [
            exe,
            "-Fourier",
            "-maxite",
            "100",
            "-zpad",
            "3",
            "-base",
            "0",
            "-prefix",
            "NULL",
            "-1Dmatrix_save",
            "poses.1D",
            "navigator.nii",
        ]
        result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"3dvolreg failed: {result.stderr or result.stdout}")
        values = np.loadtxt(folder / "poses.1D", ndmin=2)
    if values.shape != (groups, 12) or not np.isfinite(values).all():
        raise ValueError("Invalid AFNI matrix table")
    transforms = np.tile(np.eye(4), (groups, 1, 1))
    transforms[:, :3] = values.reshape(groups, 3, 4)
    # AFNI reports base-to-input transforms in DICOM LPS.
    lps = np.diag([-1, -1, 1, 1])
    return lps @ transforms @ lps


def _register_simpleitk(images, voxel_mm):
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise SetupError(
            "SimpleITK is unavailable. Install the navigator extra with "
            "pip install -e '.[navigator]' from the repository or use --motion none."
        ) from exc

    origin = -(np.array(images.shape[:3]) // 2) * voxel_mm

    def image(group):
        # SimpleITK reads NumPy arrays in ZYX order. Set physical axes to native XYZ.
        result = sitk.GetImageFromArray(np.ascontiguousarray(images[..., group].T))
        result.SetSpacing((float(voxel_mm),) * 3)
        result.SetOrigin(origin.tolist())
        return result

    fixed = image(0)

    def fit(group):
        registration = sitk.ImageRegistrationMethod()
        registration.SetNumberOfThreads(1)
        registration.SetNumberOfWorkUnits(1)
        registration.SetMetricAsCorrelation()
        registration.SetMetricSamplingStrategy(registration.REGULAR)
        registration.SetMetricSamplingPercentage(0.125, seed=42)
        registration.SetInterpolator(sitk.sitkLinear)
        registration.SetShrinkFactorsPerLevel([2, 1])
        registration.SetSmoothingSigmasPerLevel([1, 0])
        registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        registration.SetOptimizerAsRegularStepGradientDescent(
            2.0, 0.001, 80, gradientMagnitudeTolerance=1e-9
        )
        registration.SetOptimizerScalesFromPhysicalShift()
        transform = sitk.VersorRigid3DTransform()
        registration.SetInitialTransform(transform, inPlace=True)
        registration.Execute(fixed, image(group))
        if not registration.GetMetricNumberOfValidPoints():
            raise ValueError(f"SimpleITK found no navigator overlap for group {group}")
        matrix = np.eye(4)
        matrix[:3, :3] = np.reshape(transform.GetMatrix(), (3, 3))
        matrix[:3, 3] = transform.TransformPoint((0.0, 0.0, 0.0))
        return matrix

    with ThreadPoolExecutor(max_workers=4) as pool:
        return np.stack([np.eye(4), *pool.map(fit, range(1, images.shape[-1]))])


def interpolate_imaging_poses(
    transforms, imaging_trs, navigator_trs, readout_time_ticks=None
):
    """Interpolate trailing navigator poses at each preceding imaging readout."""
    from scipy.spatial.transform import Rotation, Slerp

    transforms = np.asarray(transforms, dtype=np.float64)
    groups = len(transforms)
    if (
        transforms.shape != (groups, 4, 4)
        or min(groups, imaging_trs, navigator_trs) < 1
    ):
        raise ValueError("Expected one pose and positive TR counts per group")
    group_trs = imaging_trs + navigator_trs
    if readout_time_ticks is None:
        times = np.arange(groups * group_trs).reshape(groups, group_trs)
    else:
        times = np.asarray(readout_time_ticks, dtype=np.float64)
        if (
            times.shape != (groups, group_trs)
            or not np.isfinite(times).all()
            or not np.all(np.diff(times.ravel()) > 0)
        ):
            raise ValueError("Expected increasing readout times for every acquired TR")

    poses = np.broadcast_to(transforms[:, None], (groups, imaging_trs, 4, 4)).copy()
    if groups > 1:
        centers = times[:, imaging_trs:].mean(axis=1)
        # Every image TR in group g > 0 is bracketed by navigators g-1 and g.
        # No pose precedes group zero, which retains its measured transform.
        query = times[1:, :imaging_trs].ravel()
        rotations = Slerp(centers, Rotation.from_matrix(transforms[:, :3, :3]))
        poses[1:, :, :3, :3] = (
            rotations(query).as_matrix().reshape(-1, imaging_trs, 3, 3)
        )
        for axis in range(3):
            translation = np.interp(query, centers, transforms[:, axis, 3])
            poses[1:, :, axis, 3] = translation.reshape(-1, imaging_trs)
    return poses


def correct_imaging(imaging, trajectory, transforms, voxel_mm, xp=np):
    """Phase owned CKGT data and rotate coordinates using group or per-TR poses."""
    groups, trs = imaging.shape[2:]
    if trajectory.shape != (3, *imaging.shape[1:]) or transforms.shape not in (
        (groups, 4, 4),
        (groups, trs, 4, 4),
    ):
        raise ValueError("Navigator groups and imaging geometry disagree")
    if not np.isfinite(voxel_mm) or voxel_mm <= 0 or not np.isfinite(transforms).all():
        raise ValueError(
            "Motion correction requires finite poses and positive voxel spacing"
        )
    if imaging.dtype.kind != "c":
        raise ValueError("Motion correction requires complex imaging samples")
    per_tr = transforms.ndim == 4
    rotation_axes = "tij,ist->jst" if per_tr else "ij,ist->jst"
    translation_axes = "ti,ist->st" if per_tr else "i,ist->st"
    corrected = np.empty(trajectory.shape, dtype=np.float32)
    for g, matrix in enumerate(transforms):
        # Resolve sub-voxel rotations and phase in double precision per group.
        k = xp.asarray(trajectory[:, :, g], dtype=xp.float64)
        pose = xp.asarray(matrix, dtype=xp.float64)
        rotated = xp.einsum(rotation_axes, pose[..., :3, :3], k).astype(xp.float32)
        offset = xp.einsum(translation_axes, pose[..., :3, 3], k)
        phase = xp.exp((2j * np.pi / voxel_mm) * offset).astype(imaging.dtype)
        # The archive owns host-backed coil data. Transfer just the common
        # phase and apply it in place, retaining device residency for GPU inputs.
        if xp is not np and isinstance(imaging, np.ndarray):
            phase = phase.get()
        imaging[:, :, g] *= phase
        corrected[:, :, g] = rotated if xp is np else rotated.get()
    return corrected
