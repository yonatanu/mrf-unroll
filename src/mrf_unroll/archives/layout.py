"""Shared staging for frame-major complex MRF samples."""

import numpy as np

from ..scanners import scanner_info

# Crop the calibration table to the central half of its radius.
CALIBRATION_VOXEL_RATIO = 2


def validate_sequence(scanner_name, sequence, allow_unknown_sequence=False):
    scanner = scanner_info(scanner_name)
    if sequence in scanner["sequences"]:
        return
    if not allow_unknown_sequence:
        raise ValueError(
            f"Unsupported {scanner_name} sequence: {sequence}. "
            f"Known names include {', '.join(scanner['sequences'])}"
        )


def calibration_order(count):
    """Acquired echo indices in interleaved four-contrast order."""
    if count % 4:
        raise ValueError("Calibration TR count must be divisible by four")
    first = np.arange(0, count // 2, 2)
    second = first + count // 2
    return np.column_stack((first, second, first + 1, second + 1)).ravel()


def _layout(scanner, header):
    ng = header["imaging_groups"]
    nd = header["dummy_groups"]
    nt = header["group_trs"]
    ni = scanner["imaging_trs"]
    nc = header["coils"]
    if min(ng, nc, header["arm_stride"]) < 1 or nd < 0 or nt < ni:
        raise ValueError(f"Invalid acquisition dimensions: {header}")
    if ng * header["arm_stride"] > scanner["r1_groups"]:
        raise ValueError("Acquired groups and stride exceed the imaging arm table")
    nv = nt - ni
    limit = scanner.get("max_navigator_trs", 40)
    if nv > limit:
        raise ValueError(f"Supplied navigator trajectory covers at most {limit} TRs")
    ncal = header["calibration_trs"]
    if header["bs_enabled"] and not 0 <= ncal <= nd * nt:
        raise ValueError("Calibration count exceeds available dummy frames")
    if header["bs_enabled"] not in (0, 1):
        raise ValueError("Invalid B0/B1 calibration flag")
    # At 7T the calibration may fill all dummy groups.
    available = nd * nt
    usable = (
        header["bs_enabled"]
        and ncal >= 480
        and (ncal < available or scanner.get("allow_full_calibration", False))
    )
    order = np.argsort(calibration_order(ncal)) if usable else np.empty(0, int)
    prefix = scanner["adc_prefix"]
    ki, kn, kc = (
        scanner["tables"][key]["readout_samples"]
        for key in ("imaging", "navigator", "calibration")
    )
    needed = max(ki, kn if nv else 0, kc if usable else 0)
    if header["adc_samples"] - prefix < needed:
        raise ValueError("ADC readout is shorter than the sequence trajectory")

    return order, (ng, ni, nc, ki), (ng, nv, nc, kn), (len(order), nc, kc)


def write_groups(
    scanner_name, header, groups, *, allow_unknown_sequence=False, sampling_for=None
):
    """Consume (TR, coil, ADC) blocks, including initial dummy groups."""
    scanner = scanner_info(scanner_name)
    validate_sequence(scanner_name, header["sequence"], allow_unknown_sequence)
    order, imaging_shape, navigator_shape, calibration_shape = _layout(scanner, header)
    acquired, ni, nc, ki = imaging_shape
    sampling = sampling_for(acquired) if sampling_for else None
    used = sampling.source_groups if sampling else acquired
    retained = sampling.retained_groups if sampling else acquired
    stride = used // retained
    imaging_shape = (retained, ni, nc, ki)
    navigator_shape = (used, *navigator_shape[1:])
    nv, kn = navigator_shape[1], navigator_shape[-1]
    kc = calibration_shape[-1]
    nd, nt = header["dummy_groups"], header["group_trs"]
    ncal = header["calibration_trs"]
    prefix = scanner["adc_prefix"]

    imaging = np.empty(imaging_shape, np.complex64)
    navigator = np.empty(navigator_shape, np.complex64)
    calibration = np.empty(calibration_shape, np.complex64)
    seen = 0
    for g, block in enumerate(groups):
        if g >= nd + acquired or block.shape != (nt, nc, header["adc_samples"]):
            raise ValueError(f"Unexpected group {g} or shape {block.shape}")
        seen += 1
        data = block[..., prefix:]
        if g < nd:
            for t in range(min(nt, max(0, len(order) - g * nt))):
                frame = g * nt + t
                line = data[t]
                shift = scanner["calibration_readout_shift"]
                if shift and frame < ncal // 2 and frame % 2:
                    # Rotate the complete post-ADC readout before truncating.
                    line = np.roll(line, -shift, axis=-1)
                calibration[order[frame]] = line[:, :kc]
        else:
            a = g - nd
            if a >= used:
                continue
            navigator[a] = data[ni:, :, :kn]
            group, offset = divmod(a, stride)
            trs = slice(-offset % stride, ni, stride)
            imaging[group, trs] = data[trs, :, :ki]
    if seen != acquired + nd:
        raise ValueError(f"Expected {acquired + nd} groups, received {seen}")
    meta = dict(
        header,
        allow_unknown_sequence=allow_unknown_sequence,
        acquired_groups=acquired,
        used_groups=used,
        imaging_groups=retained,
        arm_stride=stride if sampling else header["arm_stride"],
        acceleration=scanner["r1_groups"] / retained,
        bs_enabled=bool(header["bs_enabled"]),
        scanner=scanner_name,
        adc_prefix=prefix,
        imaging_trs=ni,
        navigator_trs=nv,
        retained_calibration_trs=len(order),
    )
    if "readout_time_ticks" in meta:
        meta["readout_time_ticks"] = meta["readout_time_ticks"][:used]
    return (
        imaging.transpose(2, 3, 0, 1),
        navigator.transpose(2, 3, 0, 1),
        calibration.transpose(1, 2, 0),
        meta,
    )
