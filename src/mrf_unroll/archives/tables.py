"""Pair scanner-order MRF readouts with acquisition trajectories and weights."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..models import verify
from ..sampling import interleaved_indices
from ..scanners import scanner_info
from .layout import CALIBRATION_VOXEL_RATIO


@dataclass
class PairedReadouts:
    kspace: np.ndarray
    trajectory: np.ndarray  # XYZ, then the non-coil k-space axes
    dcf: np.ndarray  # non-coil k-space axes


@dataclass
class PairedArchive:
    imaging: PairedReadouts
    navigator: PairedReadouts
    calibration: PairedReadouts
    metadata: dict


def _imaging(k, dcf, shape, arm_stride):
    samples, groups, trs = shape
    if k.shape[1] != samples or k.shape[-1] != trs:
        raise ValueError("Imaging table disagrees with the sample or TR count")
    if arm_stride < 1 or arm_stride * groups > k.shape[2]:
        raise ValueError("Acquired groups and arm stride exceed the imaging arm table")
    if arm_stride == 1:
        return k[:, :, :groups, :], dcf[:, :groups, :]
    arm, tr = interleaved_indices(groups, trs, arm_stride)
    return k[:, :, arm, tr], dcf[:, arm, tr]


def _navigator(k, dcf, shape, imaging_trs):
    samples, _, trs = shape
    if k.shape[1:3] != (samples, 1) or k.shape[-1] < imaging_trs + trs:
        raise ValueError("Navigator table disagrees with the acquired readouts")
    selected = slice(imaging_trs, imaging_trs + trs)
    return k[..., selected], dcf[..., selected]


def _calibration(k, dcf, shape, scanner_name):
    samples, trs = shape
    radius = np.linalg.norm(k[:, :, 0], axis=0)
    voxel_ratio = CALIBRATION_VOXEL_RATIO
    cutoff = radius.max() / voxel_ratio
    mask = radius <= cutoff if scanner_name == "ge-1mm" else radius < cutoff
    if not np.array_equal(np.flatnonzero(mask), np.arange(samples)):
        raise ValueError("Central calibration samples disagree with the ADC prefix")
    if trs % 4 or trs > k.shape[-1]:
        raise ValueError("Calibration table cannot cover the four-contrast groups")
    # Each echo-reordered quartet uses the same arm.
    arm = np.arange(trs) // 4
    # Express the retained coordinates in cycles per calibration voxel.
    return voxel_ratio * k[:, :samples, arm], dcf[:samples, arm]


def asset_directory(directory, scanner):
    """Locate the trajectory and DCF tables for this scanner."""
    from ..models import data_directory

    if directory is None:
        directory = data_directory() / "sequence-assets"
    root = Path(directory).expanduser().resolve()
    imaging = scanner_info(scanner)["tables"]["imaging"]["trajectory"]["file"]
    if root.name == scanner and (root / imaging).is_file():
        return root
    if (root / scanner / imaging).is_file():
        return root / scanner
    raise FileNotFoundError(
        f"Missing {scanner}/{imaging} in {root}. Set --assets or MRF_UNROLL_DATA."
    )


def _stream_tables(scan, role, root):
    scanner = scan.metadata["scanner"]
    shape = getattr(scan, role).shape[1:]
    if shape[-1] == 0:
        if role == "navigator":
            shape = (shape[0], 1, 0)
        return np.empty((3, *shape), np.float32), np.empty(shape, np.float32)

    entry = scanner_info(scanner)["tables"][role]

    def read(field):
        item = entry[field]
        path = root / item["file"]
        verify(path, item["sha256"])
        return np.load(path, mmap_mode="c", allow_pickle=False)

    k, dcf = read("trajectory"), read("dcf")
    if k.ndim != len(shape) + 1 or k.shape != (3, *dcf.shape):
        raise ValueError(f"Incompatible trajectory and DCF shapes for {scanner}/{role}")
    if k.dtype != np.float32 or dcf.dtype != np.float32:
        raise ValueError(f"Expected float32 acquisition tables for {scanner}/{role}")
    # Some Siemens tables extend past the acquired ADC window. Crop the
    # readout and weights together before pairing arms, without delay trimming.
    if "table_samples" in entry:
        if k.shape[1] != entry["table_samples"]:
            raise ValueError(f"Unexpected trajectory table length for {scanner}/{role}")
        k, dcf = k[:, : shape[0]], dcf[: shape[0]]
    if role == "imaging":
        return _imaging(k, dcf, shape, scan.metadata["arm_stride"])
    if role == "navigator":
        return _navigator(k, dcf, shape, scan.metadata["imaging_trs"])
    return _calibration(k, dcf, shape, scanner)


def pair_readouts(scan, assets):
    """Attach the acquisition trajectories and DCF without serializing them."""
    directory = asset_directory(assets, scan.metadata["scanner"])
    streams = {}
    for role in ("imaging", "navigator", "calibration"):
        data = getattr(scan, role)
        trajectory, dcf = _stream_tables(scan, role, directory)
        if role == "navigator":
            shape = data.shape[1:]
            trajectory = np.broadcast_to(trajectory, (3, *shape))
            dcf = np.broadcast_to(dcf, shape)
        streams[role] = PairedReadouts(data, trajectory, dcf)
    return PairedArchive(**streams, metadata=scan.metadata)
