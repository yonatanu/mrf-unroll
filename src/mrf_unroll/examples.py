"""Extract a verified, self-contained scan from a 3T example ZIP."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .models import ASSETS, install_verified, verify


def example_archive(name):
    resolution = name.split("-")[0]
    return f"mrf-unroll-3t-{resolution}-example.zip"


def fetch_example(name, directory, source=None):
    manifest = json.loads((ASSETS / "examples.json").read_text())
    if name not in manifest:
        raise ValueError(f"Unknown example {name!r}. Available: {', '.join(manifest)}")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / name
    if destination.exists():
        for filename, entry in manifest[name].items():
            verify(destination / filename, entry["sha256"])
        return destination
    source = Path(source) if source else root / example_archive(name)
    if not source.is_file():
        raise FileNotFoundError(
            f"Download {example_archive(name)} to {source} "
            "or specify the ZIP with --source."
        )
    with TemporaryDirectory(dir=root) as temp:
        staging = Path(temp) / name
        files = {
            staging / filename: (entry["member"], entry["sha256"])
            for filename, entry in manifest[name].items()
        }
        install_verified(staging, files, source)
        staging.rename(destination)
    return destination
