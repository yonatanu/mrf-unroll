"""Build nominal reconstruction DCFs from the verified scanner tables."""

import argparse
from pathlib import Path

import numpy as np

from mrf_unroll.archives.tables import asset_directory
from mrf_unroll.density import prepare_dcf
from mrf_unroll.models import verify
from mrf_unroll.protocol import Protocol, protocol_names
from mrf_unroll.sampling import interleaved_indices
from mrf_unroll.scanners import scanner_info


def schedules(name):
    """Yield DCF inputs for the fully sampled and accelerated trajectories."""
    protocol = Protocol.load(name)
    scanner = protocol.scanner
    full = scanner_info(scanner)["r1_groups"]
    yield f"{scanner}-{full}g-s1.pt", protocol
    retro = protocol.with_settings(archive=dict(retrospective_sampling=True))
    sampling = retro.sampling_for(full)
    groups = sampling.retained_groups
    stride = sampling.source_groups // groups
    yield f"{scanner}-{groups}g-s{stride}.pt", retro


def prepare(name, tables, output):
    scanner = Protocol.load(name).scanner
    root = asset_directory(tables, scanner)
    imaging = scanner_info(scanner)["tables"]["imaging"]
    entry = imaging["trajectory"]
    path = root / entry["file"]
    verify(path, entry["sha256"])
    trajectory = np.load(path, mmap_mode="c")[:, : imaging["readout_samples"]]
    for filename, protocol in schedules(name):
        sampling = protocol.sampling_for(trajectory.shape[2])
        selected = trajectory
        if sampling:
            groups = sampling.retained_groups
            arm, tr = interleaved_indices(
                groups, trajectory.shape[-1], sampling.source_groups // groups
            )
            selected = trajectory[:, :, arm, tr]
        prepare_dcf(selected, protocol.sensitivity.matrix, output / filename, protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=protocol_names())
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.protocol, args.tables, args.output)
