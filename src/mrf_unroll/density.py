"""Choose reconstruction weights after iGROG, independently of scanner calibration."""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from warnings import warn

import numpy as np
import torch

from ._core.trajectory import (
    GRID_OVERSAMPLING,
    check_gridded_trajectory,
    oversampled_size,
)
from ._warnings import AcquisitionWarning
from .models import ASSETS, model_directory, verify

logger = logging.getLogger(__name__)


def reconstruction_dcf(request, grid, matrix, protocol, directory):
    """Return weights and provenance. Only the automatic policy may fall back."""

    settings = dict(
        im_size=matrix, oversamp=GRID_OVERSAMPLING, grad_delay=protocol.discard_readout
    )
    if request is None or request == "auto":
        scanner = protocol.scanner
        prefix = f"{scanner}-{grid.shape[1]}g-"
        root = model_directory(directory) / "dcf"
        for name, digest in json.loads((ASSETS / "dcf.json").read_text()).items():
            path = root / name
            if not name.startswith(prefix) or not path.is_file():
                continue
            # Check integrity separately. A corrupt download must fail loudly.
            verify(path, digest)
            try:
                weights = load_dcf_file(path, grid, **settings)
            except ValueError:
                # Different spiral trajectories can have the same group count.
                continue
            return weights, dict(dcf_source="bundled", dcf_file=name, dcf_sha256=digest)
        warn(
            f"No compatible bundled DCF for {scanner} on this grid and trajectory. "
            "Computing weights from the scan.",
            category=AcquisitionWarning,
        )
    elif request != "compute":
        path = Path(request)
        weights = load_dcf_file(path, grid, **settings)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        return weights, dict(dcf_source="file", dcf_sha256=digest)
    weights = gridded_dcf(grid, oversampled_size(matrix, GRID_OVERSAMPLING))
    digest = hashlib.sha256(weights.detach().cpu().contiguous().numpy()).hexdigest()
    return weights, dict(dcf_source="computed", dcf_weights_sha256=digest)


def gridded_dcf(trj, im_size):
    """Compute Pipe-Menon weights on the oversampled grid and clip the tail."""
    import sigpy as sp
    import sigpy.mri as mri

    start = trj.shape[-2] + DCF_CLIP_AT
    if start <= 0:
        raise ValueError(
            "DCF tail clipping needs at least one preceding readout sample"
        )
    dcf = mri.pipe_menon_dcf(
        sp.from_pytorch(trj),
        img_shape=im_size,
        max_iter=DCF_MAX_ITER,
        device=sp.Device(trj.get_device()),
        show_pbar=False,
    )
    dcf_t = sp.to_pytorch(dcf, requires_grad=False)

    dcf_t[..., start:] = dcf_t[..., start - 1 : start]

    minimum, maximum = torch.aminmax(dcf_t)
    if not ((minimum >= 0) & (maximum > 0) & maximum.isfinite()).item():
        raise ValueError("DCF estimation produced invalid weights")
    dcf_t = dcf_t / maximum

    return dcf_t


# Pipe-Menon settings of the recon; a DCF file must be made with the same.
DCF_MAX_ITER = 30
DCF_CLIP_AT = -12
# Every `TRJ_SAMPLE_STRIDE`-th sample of the snapped trajectory is stored for
# the consistency check (~1 % of the samples, a few MB).
TRJ_SAMPLE_STRIDE = 97
# Deviation of a case's snapped trajectory from the stored one, RMS in
# oversampled-grid cells. Allow small shifts from motion correction.
DEVIATION_WARN_CELLS = 3.0
DEVIATION_ERROR_CELLS = 10.0


def validate_readout(readout, discard, segments=1):
    retained = readout - discard
    if retained <= -DCF_CLIP_AT:
        raise ValueError(
            f"DCF needs at least {1 - DCF_CLIP_AT} retained readout samples"
        )
    if segments > retained:
        raise ValueError("B0 segment count exceeds the retained readout length")


def snap_trajectory(trj: torch.Tensor, oversamp: float) -> torch.Tensor:
    """Index-unit trajectory [... D] -> the gridded trajectory iGROG returns
    (nearest point of the `oversamp`-times finer grid, still in index units).

    Kept in iGROG's float32 arithmetic on purpose: the recon multiplies this by
    `oversamp` again, and Pipe-Menon is sensitive to the last-bit difference
    between that product and an exact integer."""
    return (trj * oversamp).round() / oversamp


def sample_snapped(trj_grid_scaled: torch.Tensor) -> torch.Tensor:
    flat = trj_grid_scaled.reshape(-1, trj_grid_scaled.shape[-1])
    return flat[::TRJ_SAMPLE_STRIDE].round().to(torch.int16)


def save_dcf_file(
    path: Path,
    dcf: torch.Tensor,
    trj_grid_scaled: torch.Tensor,
    *,
    im_size,
    oversamp: float,
    grad_delay: int,
    source: str,
) -> Path:
    payload = {
        "dcf": dcf.detach().to("cpu", torch.float32).contiguous(),
        "trj_sample": sample_snapped(trj_grid_scaled).cpu(),
        "trj_sample_stride": TRJ_SAMPLE_STRIDE,
        "matrix_size": [int(s) for s in im_size],
        "oversamp": float(oversamp),
        "grad_delay": int(grad_delay),
        "max_iter": DCF_MAX_ITER,
        "clip_at": DCF_CLIP_AT,
        "source": source,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        torch.save(payload, temporary)
        temporary.replace(path)
    return path


def load_dcf_file(
    path: Path,
    trj_grid_scaled: torch.Tensor,
    *,
    im_size,
    oversamp: float,
    grad_delay: int,
) -> torch.Tensor:
    """Load a DCF file and verify it matches this case; returns the weights
    on the trajectory's device. Raises ValueError on any mismatch."""
    if Path(path).suffix == ".npy":
        f = torch.from_numpy(np.load(path, allow_pickle=False))
    else:
        f = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(f, torch.Tensor):
        weights = f
        f = None
    elif isinstance(f, dict) and "dcf" in f:
        weights = f["dcf"]
    else:
        raise ValueError(f"{path}: expected a saved DCF or real tensor")
    if (
        not isinstance(weights, torch.Tensor)
        or not weights.is_floating_point()
        or not weights.numel()
    ):
        raise ValueError(f"{path}: expected a nonempty real floating-point dcf tensor")
    if weights.shape != trj_grid_scaled.shape[:-1]:
        raise ValueError(
            f"{path}: DCF shape {tuple(weights.shape)}, "
            f"expected {tuple(trj_grid_scaled.shape[:-1])}"
        )
    minimum, maximum = torch.aminmax(weights)
    if not (minimum >= 0 and abs(maximum.item() - 1.0) <= 1e-3):
        raise ValueError(
            f"{path}: expected nonnegative, finite DCF weights with maximum 1"
        )

    if f is None:
        logger.warning(f"{path}: bare DCF weights have no trajectory metadata")
        return weights.to(device=trj_grid_scaled.device, dtype=torch.float32)
    settings = {
        "matrix_size": list(im_size),
        "oversamp": oversamp,
        "grad_delay": grad_delay,
        "max_iter": DCF_MAX_ITER,
        "clip_at": DCF_CLIP_AT,
    }
    for key, expected in settings.items():
        if f.get(key) != expected:
            raise ValueError(
                f"{path}: {key} is {f.get(key)!r}, expected {expected!r}. "
                "Recompute the DCF."
            )
    if "trj_sample" in f or "trj_sample_stride" in f:
        if f.get("trj_sample_stride") != TRJ_SAMPLE_STRIDE:
            raise ValueError(f"{path}: unexpected DCF trajectory sample stride")
        here = sample_snapped(trj_grid_scaled).float()
        sample = f.get("trj_sample")
        if (
            not isinstance(sample, torch.Tensor)
            or sample.shape != here.shape
            or sample.is_complex()
        ):
            raise ValueError(f"{path}: invalid DCF trajectory sample")
        stored = sample.to(here)
        rms = (here - stored).norm(dim=-1).pow(2).mean().sqrt().item()
        if not rms <= DEVIATION_ERROR_CELLS:
            raise ValueError(
                f"Precomputed DCF {path} was made for a different trajectory: the "
                f"snapped samples deviate by {rms:.1f} grid cells RMS (limit "
                f"{DEVIATION_ERROR_CELLS:g}). Recompute it with mrf-unroll dcf."
            )
        level = "warning" if rms > DEVIATION_WARN_CELLS else "debug"
        getattr(logger, level)(
            f"Precomputed DCF trajectory deviation: {rms:.2f} grid cells RMS "
            f"(warn above {DEVIATION_WARN_CELLS:g})"
        )
    else:
        logger.warning(
            f"Precomputed DCF {path} has no trajectory sample to check against"
        )
    logger.debug(
        f"Using precomputed DCF {path} (source {f.get('source', '?')}, "
        f"created {f.get('created', '?')})"
    )
    return weights.to(device=trj_grid_scaled.device, dtype=torch.float32)


def prepare_dcf(trajectory, matrix, output, protocol, device="cuda:0"):
    """Save Pipe–Menon weights for repeated scans with the same trajectory."""
    import cupy

    from ._core.trajectory import scale_trajectory
    from .errors import cuda_device
    from .io import real_array
    from .protocol import Protocol

    device = cuda_device(device)
    settings = Protocol.load(protocol)
    matrix = tuple(matrix)
    if len(matrix) != 3 or min(matrix) < 1:
        raise ValueError("matrix must contain three positive dimensions")
    shape = oversampled_size(matrix, GRID_OVERSAMPLING)
    coords = real_array(trajectory, "crds")
    if coords.ndim != 4 or coords.shape[0] != 3 or not coords.numel():
        raise ValueError("Expected trajectory[3,K,R,T]")
    validate_readout(coords.shape[1], settings.discard_readout)
    coords = scale_trajectory(
        coords.permute(3, 2, 1, 0), matrix, settings.discard_readout
    )
    with torch.cuda.device(device), cupy.cuda.Device(torch.cuda.current_device()):
        grid = snap_trajectory(coords.to(device), GRID_OVERSAMPLING) * GRID_OVERSAMPLING
        check_gridded_trajectory(grid, shape)
        weights = gridded_dcf(grid, shape)
        cupy.get_default_memory_pool().free_all_blocks()
        return save_dcf_file(
            output,
            weights,
            grid,
            im_size=matrix,
            oversamp=GRID_OVERSAMPLING,
            grad_delay=settings.discard_readout,
            source=settings.name,
        )
