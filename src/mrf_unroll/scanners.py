"""Acquisition geometry, calibration constants and scanner table manifests."""

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _scanners():
    path = Path(__file__).resolve().parent / "assets/scanners.json"
    return json.loads(path.read_text())


def scanner_info(name):
    return _scanners()[name]


R1_GROUPS_1MM = scanner_info("siemens-1mm")["r1_groups"]


def scanner_names():
    return tuple(_scanners())


def is_siemens(scanner):
    return _scanners().get(scanner, {}).get("vendor") == "siemens"


def resolution_mm(scanner):
    sequence = scanner_info(scanner)
    return dict(
        imaging=sequence["imaging_voxel_mm"],
        navigator=sequence.get("navigator_voxel_mm", 4.0),
        calibration=sequence.get("calibration_voxel_mm", 4.0),
    )
