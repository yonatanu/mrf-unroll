"""Fit MR fingerprinting maps using measured relative transmit fields."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .io import real_array
from .models import model_info
from .protocol import Protocol
from .scanners import scanner_info

ArraySource = torch.Tensor | np.ndarray | str | Path

if TYPE_CHECKING:
    from mrfit import Maps


def _map_matcher():
    try:
        from mrfit import Matcher

        import_module("antstorch.bspline_flows")
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Map fitting requires {exc.name}. From the checkout, run "
            "python -m pip install '.[maps]'."
        ) from exc
    return Matcher


def _read_b1(b1, b0, matrix):
    source = "supplied"
    if b1 is None and isinstance(b0, (Path, str)) and Path(b0).suffix == ".mat":
        try:
            b1 = real_array(b0, "B1_map")
            source = "b0_mat"
        except KeyError:
            return None, "nominal"
    if b1 is None:
        return None, "nominal"
    field = real_array(b1, "B1_map")
    if field.shape != matrix:
        raise ValueError("B1 and coefficient maps must share the image grid")
    field = field.cpu()
    if not torch.isfinite(field).all():
        raise ValueError("B1 must contain finite relative field values")
    return field, source


def _pulse_adjusted_b1(b1, b0, scanner, device):
    """Apply the acquisition's rectangular RF pulse response to measured B1."""
    b0 = real_array(b0, "B0_map").to(device)
    if b0.shape != b1.shape or not torch.isfinite(b0).all():
        raise ValueError("B0 must be finite and share the B1 image grid")

    # A 2.4 ms rectangular pulse, tabulated in 1 Hz steps and centered at +2 Hz.
    hz = torch.arange(-120, 121, device=device, dtype=torch.float64)
    cycles = (hz - 2) / 100_000
    response = torch.sinc(240 * cycles) / torch.sinc(cycles)
    offset = b0.clamp(-120, 120)
    # Round half Hz away from zero, including values next to a half-Hz boundary.
    bins = (offset.double() + 0.5 * offset.sign()).long()
    # Convert B0 to the pulse frequency axis of this scanner.
    index = 120 + scanner_info(scanner)["pulse_response_sign"] * bins
    return (b1.to(device) * response[index]).to(b1)


def fit_maps(
    coefficients: torch.Tensor | np.ndarray,
    b1: ArraySource | None = None,
    *,
    b0: ArraySource | None = None,
    protocol: Protocol | str | Path,
    device: torch.device | str = "cuda:0",
    batch_size: int = 262144,
) -> Maps:
    """Fit complex [5, X, Y, Z] coefficients to T1 and T2 (ms) and relative PD.

    B1 is relative (1 is nominal). Supply B0 in Hz on the same grid for the
    pulse correction. PD uses N4 with shrink factor 3.
    """
    protocol = Protocol.load(protocol)
    field, _ = _read_b1(b1, b0, coefficients.shape[1:])
    return _fit_maps(coefficients, field, b0, protocol, device, batch_size)[0]


def _fit_maps(coefficients, b1, b0, protocol, device, batch_size):
    Matcher = _map_matcher()
    correct = protocol.b1_off_resonance_correction and b1 is not None and b0 is not None
    if correct:
        b1 = _pulse_adjusted_b1(b1, b0, protocol.scanner, device)
    name = model_info(protocol.model)["map_matcher"]
    matcher = Matcher(name, device=device, batch_size=batch_size)
    return matcher.match(coefficients, b1=b1, correct_pd=True, shrink_factor=3), correct
