"""Read the last Twix imaging measurement in Siemens MRF archives."""

import re
from pathlib import Path, PureWindowsPath
from struct import unpack

import numpy as np

from ..scanners import scanner_info
from .layout import validate_sequence, write_groups


def _last_header(source):
    """Read only the text header of the final measurement (VB or multi-RAID VD)."""
    with Path(source).open("rb") as file:

        def read(size):
            data = file.read(size)
            if len(data) != size:
                raise ValueError("Truncated Twix measurement header")
            return data

        first, count = unpack("<II", read(8))
        start = 0
        if first < 10000 and count <= 64:
            if not count:
                raise ValueError("Empty Twix measurement directory")
            # Each 152-byte entry starts with two IDs and a uint64 data offset.
            file.seek(16 + (count - 1) * 152)
            start = unpack("<Q", read(8))[0]
        file.seek(start)
        size = unpack("<I", read(4))[0]
        if not 8 <= size <= 64 * 2**20:
            raise ValueError("Invalid Twix measurement header length")
        return read(size - 4).decode("latin1")


def _preflight(source, scanner, allow_unknown_sequence=False):
    try:
        text = _last_header(source)
    except ValueError as exc:
        raise ValueError(
            f"{scanner} expects a Siemens Twix file."
            f" Cannot read {Path(source).name} ({exc})."
        ) from exc
    names = re.findall(r'(?m)^tSequenceFileName\s*=\s*"([^"]+)"', text)
    if not names:
        raise ValueError("Missing Twix sequence name")
    sequence = PureWindowsPath(names[-1]).name
    validate_sequence(scanner, sequence, allow_unknown_sequence)
    positions = re.findall(r'<ParamString\."t?PatientPosition">\s*\{\s*"([^"]+)"', text)
    if not positions or set(positions) != {"HFS"}:
        raise ValueError("Siemens archives require head-first supine (HFS) positioning")
    return sequence


def _check_slab(yaps):
    prefix = ("sSliceArray", "asSlice", "0")
    normal = [
        float(yaps.get((*prefix, "sNormal", axis), 0))
        for axis in ("dSag", "dCor", "dTra")
    ]
    angle = float(yaps.get((*prefix, "dInPlaneRot"), 0))
    if not np.allclose([*normal, angle], [0, 0, 1, 0], atol=1e-6, rtol=0):
        raise ValueError("Siemens archives require an unrotated axial slab")


def decode(source, scanner, *, allow_unknown_sequence=False, sampling_for=None):
    try:
        from mapvbvd import mapVBVD
    except ImportError as exc:
        raise ImportError("Install mrf-unroll[siemens] to load Twix data") from exc

    expected = _preflight(source, scanner, allow_unknown_sequence)
    raids = mapVBVD(str(source), quiet=True)
    measurement = raids[-1] if isinstance(raids, list) else raids
    yaps = measurement.hdr.MeasYaps
    sequence = PureWindowsPath(yaps[("tSequenceFileName",)].strip('"')).name

    if sequence != expected:
        raise ValueError("Twix sequence changed between header and measurement")
    _check_slab(yaps)
    config = scanner_info(scanner)

    def wip(name, default=None):
        i = config["wip_indices"][name]
        key = ("sWipMemBlock", "alFree", str(i))
        if default is None and key not in yaps:
            raise ValueError(f"Missing Siemens alFree[{i}] for {name}")
        value = float(yaps.get(key, default))
        if not value.is_integer():
            raise ValueError(f"Invalid Siemens alFree[{i}]: {value}")
        return int(value)

    dwell = yaps.get(("sRXSPEC", "alDwellTime", "0"))
    if dwell is not None and float(dwell) != round(config["dwell_time_s"] * 1e9):
        raise ValueError(
            f"Twix ADC dwell {dwell} ns disagrees with the imaging trajectory"
        )
    im = measurement.image
    if im.isBrokenFile:
        raise ValueError("Incomplete Twix imaging measurement")
    im.flagRemoveOS = False
    im.flagRampSampRegrid = False
    lines, subgroups = wip("lines"), wip("subgroups")
    header = dict(
        sequence=sequence,
        imaging_groups=wip("imaging_groups"),
        arm_stride=wip("arm_stride"),
        dummy_groups=wip("dummy_groups", 0),
        # Some sequences always acquire calibration and omit the switch.
        bs_enabled=wip("bs_enabled", 0) if "bs_enabled" in config["wip_indices"] else 1,
        calibration_trs=wip("calibration_trs", 0),
        group_trs=lines * subgroups,
        coils=int(im.NCha),
        adc_samples=int(im.NCol),
    )
    header["slice_position_mm"] = {
        axis: float(yaps.get(("sSliceArray", "asSlice", "0", "sPosition", axis), 0.0))
        for axis in ("dSag", "dCor", "dTra")
    }
    total = header["imaging_groups"] + header["dummy_groups"]
    sizes = dict(zip(im.dataDims, im.dataSize))
    if (
        sizes["Lin"] != lines
        or sizes["Rep"] != total * subgroups
        or any(
            n != 1
            for dim, n in sizes.items()
            if dim not in {"Col", "Cha", "Lin", "Rep"}
        )
    ):
        raise ValueError("Twix dimensions disagree with the expected Lin/Rep layout")
    labels = im.Rep.astype(np.int64) * lines + im.Lin.astype(np.int64)
    order = np.argsort(labels)
    if not np.array_equal(labels[order], np.arange(total * lines * subgroups)):
        raise ValueError("Missing or repeated Twix (Rep, Lin) acquisition")

    # Readout timestamps use the unsorted MDH order, like the Lin/Rep counters.
    timestamps = getattr(im, "timestamp", None)
    if timestamps is not None and np.size(timestamps) == labels.size:
        ticks = np.asarray(timestamps, dtype=np.float64).ravel()[order]
        ticks = ticks.reshape(total, header["group_trs"])[header["dummy_groups"] :]
        if (
            ticks.size
            and np.isfinite(ticks).all()
            and np.all(np.diff(ticks.ravel()) > 0)
        ):
            header["readout_time_ticks"] = (ticks - ticks[0, 0]).tolist()

    def groups():
        for g in range(total):
            # Lin varies fastest within each repetition.
            selection = [slice(None)] * (im.dataDims.index("Rep") + 1)
            selection[-1] = slice(g * subgroups, (g + 1) * subgroups)
            data = im[tuple(selection)].reshape(
                header["adc_samples"], header["coils"], lines, subgroups
            )
            if im.isBrokenFile:
                raise ValueError(f"Incomplete Twix imaging group {g}")
            yield data.transpose(3, 2, 1, 0).reshape(
                header["group_trs"], header["coils"], header["adc_samples"]
            )

    return write_groups(
        scanner,
        header,
        groups(),
        allow_unknown_sequence=allow_unknown_sequence,
        sampling_for=sampling_for,
    )
