"""Reconstruct Siemens or GE MRF data directly from a scan archive."""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

from .._core.misc import clean_cache, timed
from ..errors import cuda_device
from ..models import model_path
from ..protocol import Protocol
from ..recon import reconstruct
from .centering import compress_and_center_arrays
from .fields import field_arrays
from .motion import correct_archive_motion
from .output import atomic_directory
from .reader import read_archive
from .sensitivity import sensitivity_arrays
from .tables import asset_directory, pair_readouts


def _save_acquisition(folder, raw, paired):
    extra = folder / "acquisition"
    extra.mkdir()
    for role in ("imaging", "navigator", "calibration"):
        np.save(extra / f"{role}.npy", getattr(raw, role))
        stream = getattr(paired, role)
        k, w = stream.trajectory, stream.dcf
        if role == "navigator":
            k, w = k[:, :, :1], w[:, :1]
        np.save(extra / f"{role}_trajectory.npy", k)
        np.save(extra / f"{role}_dcf.npy", w)
    if "readout_time_ticks" in raw.metadata:
        np.save(extra / "readout_time_ticks.npy", raw.metadata["readout_time_ticks"])


def _save_calibration(folder, protocol, basis, scan):
    for name, array in vars(scan).items():
        if array is not None:
            np.save(folder / f"{name}.npy", array)
    np.save(folder / "acquisition/coil_basis.npy", basis)
    protocol.save(folder / "protocol.yaml")


def _calibrate(paired, protocol, stages, device):
    with timed(stages, "receive_maps", device):
        sens, samples = sensitivity_arrays(paired.imaging, protocol, device)

    record = dict(sensitivity_samples=samples)
    b0 = b1 = None
    if paired.calibration.kspace.shape[-1]:
        with timed(stages, "field_maps", device):
            (b0, b1), settings = field_arrays(paired.calibration, protocol, device)
        record.update(settings)

    return sens, b0, b1, record


def validate_archive(protocol):
    from ..scanners import scanner_info

    spec = scanner_info(protocol.scanner)
    if protocol.dwell_time_s != spec["dwell_time_s"]:
        raise ValueError(
            f"{protocol.scanner} requires"
            f" a dwell time of {spec['dwell_time_s']} seconds"
        )
    if protocol.sensitivity.matrix != tuple(spec["matrix"]):
        raise ValueError(
            f"{protocol.scanner} requires the {spec['matrix']} imaging grid"
        )


def reconstruct_archive(
    source,
    *,
    assets=None,
    protocol: Protocol,
    allow_unknown_sequence=False,
    orchestra_python=None,
    orchestra_site=None,
    intermediate_dir=None,
    device="cuda:0",
    **recon_options,
):
    """Run the full pipeline in RAM. Optionally save reconstruction inputs."""
    import cupy

    device = cuda_device(device)
    validate_archive(protocol)
    scanner = protocol.scanner
    assets = asset_directory(assets, scanner)
    model_path(protocol.model, recon_options.get("model_dir"))

    stages = {}
    folder = None
    with ExitStack() as stack:
        if intermediate_dir is not None:
            folder = stack.enter_context(atomic_directory(intermediate_dir))
        stack.enter_context(torch.cuda.device(device))
        stack.enter_context(cupy.cuda.Device(torch.cuda.current_device()))

        # Release PyTorch blocks from the previous scan before CuPy calibration.
        clean_cache()
        scan, inputs, processing = prepare_archive(
            source,
            protocol,
            assets,
            folder,
            device,
            stages,
            allow_unknown_sequence=allow_unknown_sequence,
            orchestra_python=orchestra_python,
            orchestra_site=orchestra_site,
        )
        clean_cache(clear_cupy=True)
        result = reconstruct(
            scan.kspace,
            scan.sens,
            protocol=protocol,
            trajectory=scan.trajectory,
            b0=scan.b0,
            b1=scan.b1,
            device=device,
            **recon_options,
        )
        result.info["inputs"].update(inputs)
        if scan.b1 is not None and "b1_source" in result.info["processing"]:
            processing["b1_source"] = "calibration"
        result.info["processing"].update(processing)
        result.info["performance"]["seconds"] = {
            **stages,
            **result.info["performance"]["seconds"],
        }
    return result


@dataclass
class PreparedScan:
    kspace: np.ndarray
    trajectory: np.ndarray
    sens: np.ndarray
    b0: np.ndarray | None
    b1: np.ndarray | None


def prepare_archive(source, protocol, assets, folder, device, stages, **reader_options):
    """Prepare only the arrays needed for reconstruction and release raw buffers."""
    import cupy

    scanner = protocol.scanner
    with timed(stages, "archive_read"):
        raw = read_archive(
            source,
            scanner=scanner,
            **reader_options,
            sampling_for=protocol.sampling_for,
        )
    with timed(stages, "trajectory_pairing"):
        paired = pair_readouts(raw, assets)
    if folder:
        with timed(stages, "save_acquisition"):
            _save_acquisition(folder, raw, paired)
    del raw

    arrays, basis, center = compress_and_center_arrays(
        paired, protocol, device, timings=stages
    )
    # Drop the physical-coil allocation before ESPIRiT and reconstruction.
    for role in arrays:
        getattr(paired, role).kspace = arrays[role]

    motion_record, corrected_trajectory = correct_archive_motion(
        paired, protocol, cupy, device, stages
    )
    if corrected_trajectory is not None:
        paired.imaging.trajectory = corrected_trajectory

    sens, b0, b1, calibration = _calibrate(paired, protocol, stages, device)

    trajectory = paired.imaging.trajectory
    if not trajectory.flags.f_contiguous:
        trajectory = np.ascontiguousarray(trajectory)
    scan = PreparedScan(arrays["imaging"], trajectory, sens, b0, b1)
    if folder:
        with timed(stages, "save_calibration"):
            _save_calibration(folder, protocol, basis, scan)
    meta = paired.metadata
    keys = (
        "sequence",
        "acquired_groups",
        "used_groups",
        "arm_stride",
        "retained_calibration_trs",
        "navigator_trs",
        "slice_position_mm",
    )
    inputs = {key: meta[key] for key in keys if key in meta}
    inputs["physical_coils"] = meta["coils"]
    processing = dict(
        **center,
        **calibration,
        motion_correction=motion_record,
        allow_unknown_sequence=meta["allow_unknown_sequence"],
    )
    return scan, inputs, processing
