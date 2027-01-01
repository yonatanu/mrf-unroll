"""Voxelwise synthetic MRI. See docs/contrasts.md for models and sources."""

from collections.abc import Mapping
from math import cos, inf, isfinite, prod, radians, sin

import numpy as np
import torch

# All times in ms. DIR times are both measured to the excitation.
_SPIN = {
    "t1w": dict(tr=650, te=10),
    "t2w": dict(tr=4500, te=80),
    "pdw": dict(tr=8000, te=10),
    "flair": dict(tr=15000, te=90, ti=3100, t2_prep=0),
    "t1flair": dict(tr=2500, te=10, ti=1050),
    "stir": dict(tr=3400, te=40, ti=210),
    "psir": dict(tr=6000, te=10, ti=500),
    "dir": dict(tr=15000, te=100, ti=470, first_ti=3750),
}

# Field-specific virtual protocols. Inversion targets refer to fitted MRFit
# values, which can differ substantially from reference tissue relaxation times.
_SPIN_7T = {
    "t2w": dict(tr=3900, te=61),
    "flair": dict(tr=8000, te=61, ti=1442, t2_prep=200),
    "stir": dict(tr=3400, te=40, ti=300),
    "dir": dict(tr=15000, te=30, ti=625, first_ti=3351),
}

# (cycle TR, inversion times, flip angles, GRE spacing, shots, shots before center)
_GRE = {
    "mprage": {
        3: (2300, (900,), (9,), 8, 160, 80),
        7: (3500, (1200,), (8,), 8, 288, 144),
    },
    "mp2rage": {
        3: (5000, (700, 2000), (4, 5), 5.8, 160, 80),
        7: (6000, (800, 2700), (4, 5), 6.7, 107, 35),
    },
}
CONTRASTS = (*_SPIN, *_GRE)
_SIGNED = {"psir", "mp2rage"}
_PD_THRESHOLD = 0.08


def parameters(name, field_strength=3):
    """Return a fresh dictionary of simulation parameters for a named contrast."""
    if field_strength not in (3, 7):
        raise ValueError("field_strength must be 3 or 7 tesla")
    if field_strength == 7 and name in _SPIN_7T:
        return _SPIN_7T[name].copy()
    if name in _SPIN:
        return _SPIN[name].copy()
    if name not in _GRE:
        raise ValueError(f"Unknown contrast {name!r}. Choose from {CONTRASTS}")
    tr, ti, flip, spacing, shots, before = _GRE[name][field_strength]
    settings = dict(
        tr=tr,
        ti=ti,
        flip=flip,
        spacing=spacing,
        shots=shots,
        before=before,
        efficiency=0.96,
    )
    if name == "mp2rage":
        settings["pd_threshold"] = _PD_THRESHOLD
    return settings


def _spin_echo(t1, t2, pd, *, tr, te, ti=None, first_ti=None, t2_prep=0):
    if not (0 <= te < tr and isfinite(tr)):
        raise ValueError("Expected 0 <= TE < TR in ms")
    if t2_prep:
        if not (0 < ti and 0 < t2_prep < tr - ti - te):
            raise ValueError("T2 preparation must fit between the echo and inversion")
        # Tip down, T2 decay, tip back, then invert and recover to excitation.
        before = -torch.expm1(-(tr - ti - t2_prep) / t1)
        prepared = before * torch.exp(-t2_prep / t2)
        recovery = 1 - (1 + prepared) * torch.exp(-ti / t1)
    elif ti is None:
        recovery = -torch.expm1(-tr / t1)
    else:
        if not 0 < ti < tr - te:
            raise ValueError("TI must leave time for the echo within TR")
        e_tr = torch.exp(-tr / t1)
        inversion = 1 - 2 * torch.exp(-ti / t1)
        if first_ti is None:
            recovery = inversion + e_tr
        else:
            if not ti < first_ti < tr - te:
                raise ValueError("DIR requires TI < first_ti < TR - TE")
            recovery = inversion + 2 * torch.exp(-first_ti / t1) - e_tr
    return pd * recovery * torch.exp(-te / t2)


def _readouts(t1, *, tr, ti, flip, spacing, shots, before, efficiency):
    """Signed signals at the k-space centers, per unit PD, with ideal spoiling."""
    if not (isfinite(tr) and spacing > 0 and 0 < efficiency <= 1):
        raise ValueError("Invalid cycle TR, GRE spacing or inversion efficiency")
    if not (isinstance(shots, int) and isinstance(before, int) and 0 <= before < shots):
        raise ValueError("Expected integer shot counts with 0 <= before < shots")

    # Each train and each free delay are affine in longitudinal magnetization.
    # Track the cycle starting at zero to obtain the intercept of the cycle map.
    decay = torch.exp(-spacing / t1)
    intercept = 0
    slope = -efficiency * torch.exp(-tr / t1)
    end = 0
    trains = []
    for center, angle in zip(ti, flip, strict=True):
        gap = center - before * spacing - end
        end = center + (shots - before) * spacing
        if not (gap >= 0 and end <= tr and 0 < angle < 180):
            raise ValueError("GRE trains must fit within the cycle and 0 < flip < 180")
        alpha = radians(angle)
        wait = torch.exp(-gap / t1)
        q = decay * cos(alpha)
        steady = (1 - decay) / (1 - q)
        start = 1 + (intercept - 1) * wait
        intercept = steady + (start - steady) * q**shots
        slope = slope * cos(alpha) ** shots
        trains.append((wait, q, steady, sin(alpha)))

    intercept = 1 + (intercept - 1) * torch.exp(-(tr - end) / t1)
    # Solve m = slope * m + intercept just before inversion.
    m = -efficiency * intercept / (1 - slope)
    signals = []
    for wait, q, steady, sine in trains:
        start = 1 + (m - 1) * wait
        center = steady + (start - steady) * q**before
        signals.append(center * sine)
        m = steady + (center - steady) * q ** (shots - before)
    return signals


def _signal(name, t1, pd, t2=None, *, pd_threshold=0, **settings):
    valid = (pd > pd_threshold) & pd.isfinite() & (t1 > 0) & t1.isfinite()
    t1 = torch.where(valid, t1, 1.0)
    pd = torch.where(valid, pd, 0.0)
    if name in _SPIN:
        valid = valid & (t2 > 0) & t2.isfinite()
        # Inversion recovery subtracts terms of similar magnitude near a null.
        signal = _spin_echo(
            t1.double(), torch.where(valid, t2, 1.0).double(), pd.double(), **settings
        )
        if name != "psir":
            signal = signal.abs()
    else:
        # Small errors in q near 1 accumulate over hundreds of excitations.
        signals = _readouts(t1.double(), **settings)
        if name == "mprage":
            signal = pd * signals[0].abs()
        else:
            first, second = signals
            # PD and common echo decay cancel. Preserve the relative polarity.
            power = first.square() + second.square()
            valid = valid & (power > 0)
            signal = first * second / torch.where(valid, power, 1.0)
    return torch.where(valid, signal, 0.0).to(t1.dtype)


def synthesize(
    maps,
    contrast: str,
    *,
    field_strength: int,
    device: str | torch.device | None = None,
    **overrides,
) -> torch.Tensor:
    """Synthesize one contrast from MRFit maps or a dict of t1, t2 (ms) and pd.

    T1, T2 and relative PD share the same axes, normally [X, Y, Z].
    Output follows the input grid and device. Optional device selects the compute
    device. Override the named preset with keyword arguments in ms or degrees.
    For GRE trains, ti and flip have one entry per train and t2 is unused.
    """
    settings = parameters(contrast, field_strength)
    unknown = overrides.keys() - settings.keys()
    if unknown:
        raise ValueError(f"Unknown parameters for {contrast}: {sorted(unknown)}")
    if any(v is None for v in overrides.values()):
        raise ValueError("Expected numeric sequence parameters")
    settings.update(overrides)
    if "pd_threshold" in settings and not 0 <= settings["pd_threshold"] < inf:
        raise ValueError("Expected a finite, nonnegative PD threshold")
    if contrast in _GRE:
        count = 2 if contrast == "mp2rage" else 1
        for key in ("ti", "flip"):
            if isinstance(settings[key], (int, float)):
                settings[key] = (settings[key],)
        if any(len(settings[k]) != count for k in ("ti", "flip")):
            raise ValueError(f"Expected {count} TI and flip values")

    def tensor(key):
        value = maps[key] if isinstance(maps, Mapping) else getattr(maps, key)
        return torch.as_tensor(value)

    keys = ("t1", "pd", "t2") if contrast in _SPIN else ("t1", "pd")
    inputs = tuple(tensor(k) for k in keys)
    t1 = inputs[0]
    if any(x.shape != t1.shape or x.device != t1.device for x in inputs):
        raise ValueError("T1, T2 and PD must share shape and device")
    if any(x.is_complex() for x in inputs) or not t1.numel():
        raise ValueError("Expected nonempty real maps")
    dtype = (
        torch.float64
        if any(x.dtype == torch.float64 for x in inputs)
        else torch.float32
    )

    def evaluate(sl):
        batch = (x[sl].to(device=device, dtype=dtype) for x in inputs)
        return _signal(contrast, *batch, **settings)

    block_size = 2**22
    if t1.numel() <= block_size:
        return evaluate(...).to(t1.device)
    # Bound temporary storage even for a 440³ scan and strided MRFit outputs.
    output = torch.empty(t1.shape, dtype=dtype, device=t1.device)
    block = max(1, block_size // prod(t1.shape[1:]))
    for start in range(0, t1.shape[0], block):
        sl = slice(start, start + block)
        output[sl] = evaluate(sl)
    return output


def sample_grid(shape):
    """Regular grid for estimating one window per volume across all slices."""
    step = max(1, round(max(shape) / 64))
    return (slice(None, None, step),) * len(shape)


def window(signal, pd, name):
    """Return the linear display window from a sample of signal and relative PD."""
    foreground = (pd > _PD_THRESHOLD) & np.isfinite(pd) & np.isfinite(signal)
    if not foreground.any():
        return 0.0, 0.0
    low, high = np.percentile(signal[foreground], [0.25, 99.75])
    return (float(low) if name in _SIGNED else 0.0), float(high)


def display(signal, pd, name, limits):
    """Scale a synthesized NumPy volume or slice to [0, 1] without modifying it."""
    low, high = limits
    if high <= low:
        return np.zeros_like(signal, dtype=np.float32)
    pixels = np.subtract(signal, low, dtype=np.float32)
    pixels /= high - low
    np.clip(pixels, 0, 1, out=pixels)
    if name in _SIGNED:
        # Zero in a signed image would otherwise display as gray in the air.
        pixels[~np.isfinite(pd) | (pd <= _PD_THRESHOLD)] = 0
    return pixels
