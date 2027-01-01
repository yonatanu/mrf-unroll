"""Decode a vendor MRF acquisition into host memory."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from ..errors import SetupError
from ..scanners import is_siemens


@dataclass
class ArchiveReadouts:
    imaging: np.ndarray  # coil, readout, group, TR
    navigator: np.ndarray  # coil, readout, group, TR
    calibration: np.ndarray  # coil, readout, contrast-interleaved TR
    metadata: dict


def _orchestra_command(source, python, site):
    env = os.environ.copy()
    if site:
        env["PYTHONPATH"] = str(Path(site).resolve(strict=True))
    executable = os.fspath(python or sys.executable)
    if os.path.dirname(executable):
        executable = os.path.abspath(executable)
    return [
        executable,
        str(Path(__file__).with_name("ge.py")),
        str(source),
    ], env


def read_archive(
    source,
    *,
    scanner,
    allow_unknown_sequence=False,
    orchestra_python=None,
    orchestra_site=None,
    sampling_for=None,
):
    """Return cleaned scanner-order arrays in host RAM, including GE SDK IPC."""
    source = Path(source).resolve(strict=True)
    if is_siemens(scanner):
        from .siemens import decode

        return ArchiveReadouts(
            *decode(
                source,
                scanner,
                allow_unknown_sequence=allow_unknown_sequence,
                sampling_for=sampling_for,
            )
        )
    if scanner != "ge-1mm":
        raise ValueError(f"Unknown archive scanner: {scanner}")
    from .layout import write_groups

    try:
        command, env = _orchestra_command(source, orchestra_python, orchestra_site)
        check = subprocess.run(
            [command[0], "-c", "from GERecon import Archive"],
            env=env,
            capture_output=True,
        )
        check.check_returncode()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SetupError(
            "Cannot import GE Orchestra. Specify --orchestra-python and"
            " --orchestra-site for the installed SDK."
        ) from exc
    if not h5py.is_hdf5(source):
        raise ValueError(f"ge-1mm expects a GE ScanArchive. Check {source.name}.")
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as stream, TemporaryDirectory() as scratch:
        try:
            proc = subprocess.Popen(
                [*command, str(writer)],
                cwd=scratch,
                env=env,
                pass_fds=(writer,),
            )
        finally:
            os.close(writer)
        try:
            line = stream.readline()
            if not line:
                raise SetupError(
                    f"GE worker exited before the header (status {proc.wait()})."
                    f" Check the ScanArchive and Orchestra installation."
                )
            header = json.loads(line)

            def groups():
                block = np.empty(
                    (header["group_trs"], header["coils"], header["adc_samples"]),
                    np.complex64,
                )
                while count := stream.readinto(block):
                    if count != block.nbytes:
                        raise ValueError("Truncated GE group from Orchestra worker")
                    yield block

            scan = ArchiveReadouts(
                *write_groups(
                    scanner,
                    header,
                    groups(),
                    allow_unknown_sequence=allow_unknown_sequence,
                    sampling_for=sampling_for,
                )
            )
            if proc.wait() != 0:
                raise SetupError(
                    f"GE Orchestra worker exited with status {proc.returncode}"
                )
            return scan
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
