"""Orchestra worker. Run with the Python interpreter matching GERecon's ABI."""

import json
import os
import sys
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def raw_frames(archive):
    for _ in range(archive.Metadata()["controlCount"]):
        control = archive.NextControl()
        if control["opcode"] in (1, 16):
            yield archive.NextFrame()


def frame_groups(frames, nt, coils, samples):
    block = np.empty((nt, coils, samples), np.complex64)
    t = 0
    for frame in frames:
        if frame.shape != (samples, coils):
            raise ValueError(f"Unexpected GE frame shape {frame.shape}")
        block[t] = frame.T
        t += 1
        if t == nt:
            yield block
            t = 0
    if t:
        raise ValueError(f"Truncated final GE group ({t} frames)")


def header_integer(image, key):
    value = float(image[key])
    if not value.is_integer():
        raise ValueError(f"Invalid GE {key}: {value}")
    return int(value)


def decode(source, pipe):
    from GERecon import Archive

    with TemporaryDirectory() as products:
        archive = Archive(str(source), products)
        image = archive.Header()["rdb_hdr_image"]
        frames = raw_frames(archive)
        first = next(frames, None)
        if first is None or first.ndim != 2:
            raise ValueError("Expected GE MRF frames in readout × coil order")
        samples, coils = first.shape
        if coils != archive.Metadata()["numChannels"]:
            raise ValueError("GE frame coil count disagrees with archive metadata")
        header = {
            "sequence": Path(image["psdname"]).name,
            "imaging_groups": header_integer(image, "user2"),
            "arm_stride": header_integer(image, "user1"),
            "dummy_groups": header_integer(image, "user5"),
            "bs_enabled": header_integer(image, "user6"),
            "calibration_trs": header_integer(image, "user7"),
            "coils": int(archive.Metadata()["numChannels"]),
            "adc_samples": samples,
            "group_trs": 540,
        }
        groups = frame_groups(chain((first,), frames), 540, coils, samples)
        pipe.write(json.dumps(header).encode() + b"\n")
        for block in groups:
            pipe.write(memoryview(block).cast("B"))


if __name__ == "__main__":
    with os.fdopen(int(sys.argv[2]), "wb") as pipe:
        decode(Path(sys.argv[1]), pipe)
