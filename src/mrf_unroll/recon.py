"""Reconstruction from coil data and calibrated sensitivity maps."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING
from warnings import warn

import torch

from ._core.misc import clean_cache, reconstruction_seed, timed
from ._core.trajectory import GRID_OVERSAMPLING, oversampled_size, scale_trajectory
from ._warnings import AcquisitionWarning
from .contrast import CONTRASTS, parameters, synthesize
from .density import validate_readout
from .errors import cuda_device
from .io import read_array, real_array
from .maps import ArraySource, _fit_maps, _map_matcher, _read_b1
from .models import load_model, model_info
from .protocol import Protocol
from .scanners import scanner_info

if TYPE_CHECKING:
    from mrfit import Maps


@dataclass
class Reconstruction:
    coefficients: torch.Tensor
    maps: Maps | None
    info: dict
    contrasts: dict[str, torch.Tensor] = field(default_factory=dict)


def _read_scan(kspace, trajectory, sens, b0, protocol):
    if trajectory is None:
        if not isinstance(kspace, (str, Path)) or Path(kspace).suffix not in (
            ".mat",
            ".npz",
            ".pt",
            ".pth",
        ):
            raise ValueError("Pass trajectory for single-array inputs")
        trajectory = kspace
    raw = read_array(kspace, "raw")
    coords = real_array(trajectory, "crds")
    coils = read_array(sens, "sens")
    if raw.ndim != 4 or not raw.is_complex() or coords.shape != (3, *raw.shape[1:]):
        raise ValueError("Expected complex raw[C,K,R,T] and trajectory[3,K,R,T]")
    if coils.ndim != 4 or not coils.is_complex() or coils.shape[-1] != raw.shape[0]:
        raise ValueError("sens[X,Y,Z,C] must match the k-space coil count")
    if not raw.numel() or not coils.numel():
        raise ValueError("K-space and sensitivity dimensions must be positive")
    oversampled_size(coils.shape[:3], GRID_OVERSAMPLING)
    if protocol.reconstruction_coils and raw.shape[0] < protocol.reconstruction_coils:
        warn(
            f"{protocol.name} requests {protocol.reconstruction_coils} virtual coils. "
            f"Using all {raw.shape[0]} supplied coils.",
            category=AcquisitionWarning,
        )
    if protocol.groups_per_tr is not None and raw.shape[2] != protocol.groups_per_tr:
        warn(
            f"{protocol.name} specifies {protocol.groups_per_tr} groups per TR. "
            f"Continuing with the input count of {raw.shape[2]}.",
            category=AcquisitionWarning,
        )
    if raw.shape[-1] != 500:
        raise ValueError("Expected 500 TRs in acquisition order")
    validate_readout(
        raw.shape[1],
        protocol.discard_readout,
        protocol.b0_segments if b0 is not None else 1,
    )
    field = None if b0 is None else real_array(b0, "B0_map")
    if field is not None and tuple(field.shape) != tuple(coils.shape[:3]):
        raise ValueError("B0 and sensitivity maps must share the image grid")
    if field is not None and not torch.isfinite(field).all():
        raise ValueError("B0 must contain finite values in Hz")
    coords = scale_trajectory(
        coords.permute(3, 2, 1, 0), coils.shape[:3], protocol.discard_readout
    )
    for block in coords.split(16, dim=0):
        if (block[..., 1:, :] == block[..., :-1, :]).all(dim=-1).any():
            raise ValueError(
                "iGROG needs distinct consecutive coordinates on each retained readout"
            )
    raw = raw[:, protocol.discard_readout :].permute(0, 3, 2, 1).to(torch.complex64)
    return raw, coords, coils.movedim(-1, 0).to(torch.complex64), field


def _check_acceleration(checkpoint, model, groups):
    trained = checkpoint["training_acceleration"]
    full = checkpoint["r1_groups_per_tr"]
    acceleration = full / groups
    sampling = f"R{acceleration:g} from {groups} of {full} groups per TR"
    if acceleration != trained:
        warn(
            f"{model} was trained at R{trained}. Input has {sampling}. "
            "Continuing with the selected checkpoint.",
            category=AcquisitionWarning,
        )
    return acceleration


def _input_record(raw, coils, protocol):
    checkpoint = model_info(protocol.model)
    matrix = tuple(coils.shape[1:])
    expected = tuple(scanner_info(protocol.scanner)["matrix"])
    if matrix != expected:
        warn(
            f"{protocol.model} expects matrix {expected}."
            f" Continuing with sensitivity matrix {matrix}.",
            category=AcquisitionWarning,
        )
    groups = raw.shape[2]
    return dict(
        matrix=matrix,
        retained_groups=groups,
        acceleration=_check_acceleration(checkpoint, protocol.model, groups),
        input_coils=raw.shape[0],
        coils_used=min(raw.shape[0], protocol.reconstruction_coils),
        samples_per_readout=raw.shape[-1] + protocol.discard_readout,
    )


def _run_record(protocol, inputs, processing, stages, device, maps):
    checkpoint = model_info(protocol.model)
    versions = dict(
        mrf_unroll=version("mrf-unroll"),
        igrog=version("igrog"),
        torch=str(torch.__version__),
        torchlinops=version("torch-named-linops"),
        model_sha256=checkpoint["sha256"],
    )
    if maps:
        versions["mrfit"] = version("mrfit")
        processing["matcher"] = checkpoint["map_matcher"]
    return dict(
        versions=versions,
        protocol=protocol.settings(),
        inputs=inputs,
        processing=processing,
        performance=dict(
            gpu=torch.cuda.get_device_name(device),
            seconds=stages,
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
        ),
    )


@torch.inference_mode(False)
def reconstruct(
    kspace: ArraySource,
    sens: ArraySource,
    *,
    protocol: Protocol | str | Path,
    trajectory: ArraySource | None = None,
    b0: ArraySource | None = None,
    b1: ArraySource | None = None,
    maps: bool = False,
    contrast: str | tuple[str, ...] | list[str] = (),
    compile: bool = True,
    model_dir: str | Path | None = None,
    cache_dir: str | Path = "~/.cache/mrf-unroll/compile",
    device: str | torch.device = "cuda:0",
    dcf: str | Path | None = None,
    seed: int = 42,
) -> Reconstruction:
    """Return CPU coefficients [5, X, Y, Z], optional maps and synthetic images.

    Supply complex k-space [coil, sample, group, TR], trajectory [3, sample,
    group, TR] in XYZ cycles/voxel and complex sensitivities [X, Y, Z, coil].
    Fields share that grid. B0 is in Hz and B1 is relative (1 is nominal).
    T1 and T2 are in ms. Relative PD is N4 corrected.

    With dcf=None or "auto", use compatible bundled weights when available.
    Use "compute" for this scan's gridded trajectory or pass a PT or NPY path.
    Pass a contrast name or sequence of names to enable map fitting and synthesis.
    """
    if isinstance(contrast, str):
        contrast = (contrast,)
    contrast = tuple(dict.fromkeys(contrast))
    for name in contrast:
        if name not in CONTRASTS:
            raise ValueError(f"Unknown contrast {name!r}. Choose from {CONTRASTS}")
    maps = maps or bool(contrast)

    import cupy

    from ._core.compile_cache import compile_denoiser
    from ._core.encoding import build_encoding, compute_ahb_scale
    from ._core.gridding import run_igrog

    protocol = Protocol.load(protocol)
    device = cuda_device(device)
    stages = {}
    with (
        torch.cuda.device(device),
        cupy.cuda.Device(torch.cuda.current_device()),
        reconstruction_seed(seed, device),
    ):
        torch.cuda.reset_peak_memory_stats(device)
        with timed(stages, "load", device):
            raw, coords, coils, field = _read_scan(
                kspace, trajectory, sens, b0, protocol
            )
            inputs = _input_record(raw, coils, protocol)
            processing = dict(
                seed=seed,
                compile=compile,
                b0_segments_used=protocol.b0_segments if field is not None else 1,
            )
            if maps:
                _map_matcher()
                b1_field, processing["b1_source"] = _read_b1(b1, b0, inputs["matrix"])
                fit_b0 = field
            model, architecture = load_model(protocol, model_dir, "cpu")
        with timed(stages, "igrog", device), torch.enable_grad():
            gridded, coords_grid = run_igrog(raw, coords, coils, device)
            del raw, coords
            clean_cache()
        with torch.no_grad():
            operator, data, undo_rotation, dcf_info = build_encoding(
                gridded,
                coords_grid,
                coils,
                field,
                protocol,
                dcf,
                stages,
                device,
                model_dir,
            )
            del gridded, coords_grid, coils, field
            with timed(stages, "initialization", device):
                adjoint = operator.H(data)
                normalization = {}
                scale = compute_ahb_scale(
                    operator, data, adjoint, diagnostics=normalization
                )
                del data
                clean_cache()
            with timed(stages, "unroll", device):
                model.to(device)
                with compile_denoiser(
                    model, architecture, inputs["matrix"], device, cache_dir, compile
                ) as cache_hit:
                    image = model(operator, adjoint, scale)
            del operator, adjoint, model
            with timed(stages, "basis", device):
                coefficients = undo_rotation(image.cpu())
                del image
                clean_cache()
        fitted = None
        if maps:
            with timed(stages, "maps", device):
                fitted, correct = _fit_maps(
                    coefficients,
                    b1_field,
                    b0=fit_b0,
                    protocol=protocol,
                    device=device,
                    batch_size=(
                        262144
                        if torch.cuda.mem_get_info(device)[0] >= 12 * 2**30
                        else 65536
                    ),
                )
            processing["b1_pulse_response_applied"] = correct
        processing.update(
            dcf_info, normalization=normalization, artifact_cache_hit=cache_hit
        )
        images = _synthesize_contrasts(
            contrast, fitted, protocol, processing, stages, device
        )
        info = _run_record(protocol, inputs, processing, stages, device, maps)
        return Reconstruction(coefficients, fitted, info, images)


def _synthesize_contrasts(contrast, fitted, protocol, info, stages, device):
    images = {}
    if contrast:
        field_strength = scanner_info(protocol.scanner)["field_strength_t"]
        info["contrast_field_t"] = field_strength
        info["contrasts"] = {}
        for name in contrast:
            info["contrasts"][name] = parameters(name, field_strength)
            with timed(stages, f"contrast_{name}", device):
                images[name] = synthesize(
                    fitted, name, field_strength=field_strength, device=device
                )
    return images
