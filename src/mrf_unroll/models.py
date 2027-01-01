import hashlib
import json
import os
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

ASSETS = Path(__file__).with_name("assets")


def model_name(name):
    """Resolve a model identifier without a width to the width 48 checkpoint."""
    if not isinstance(name, str) or not name:
        raise ValueError("Expected a nonempty model name")
    if name.endswith(("-ch32", "-ch48")):
        return name
    return f"{name}-ch48"


def data_directory():
    return Path(os.environ.get("MRF_UNROLL_DATA", "data")).expanduser()


def model_directory(directory=None):
    return Path(directory).expanduser() if directory else data_directory() / "models"


def install_verified(root, files, source):
    """Verify existing members and stage all missing files before publishing."""
    missing = {}
    for target, (member, digest) in files.items():
        if target.exists():
            verify(target, digest)
        else:
            missing[target] = (member, digest)
    if not missing:
        return
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp, ZipFile(source) as archive:
        for target, (member, digest) in missing.items():
            if member not in archive.namelist():
                raise ValueError(f"Missing {member} in {archive.filename}")
            staged = Path(temp) / target.relative_to(root)
            staged.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as reader, staged.open("wb") as output:
                shutil.copyfileobj(reader, output, length=8 * 2**20)
            verify(staged, digest)
        for target in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            (Path(temp) / target.relative_to(root)).replace(target)


@lru_cache(maxsize=1)
def _manifest(path):
    return json.loads(path.read_text())


def model_info(name):
    name = model_name(name)
    manifest = _manifest(ASSETS / "models.json")
    if name not in manifest:
        raise ValueError(f"Unknown model {name!r}")
    return manifest[name].copy()


def model_path(name, directory=None, *, source=None):
    entry = model_info(name)
    root = model_directory(directory)
    name = model_name(name)
    path = root / f"{name}.pt"
    if source is not None:
        files = {path: entry["sha256"]}
        dcfs = json.loads((ASSETS / "dcf.json").read_text())
        for filename, digest in dcfs.items():
            if filename.startswith(entry["scanner"] + "-"):
                files[root / "dcf" / filename] = digest
        install_verified(
            root,
            {
                target: (f"models/{target.relative_to(root).as_posix()}", digest)
                for target, digest in files.items()
            },
            source,
        )
        return path
    if not path.is_file():
        from .protocol import Protocol, protocol_names

        preset = next(
            n
            for n in protocol_names()
            if Protocol.load(n).model.removesuffix("-ch48") == entry["protocol"]
        )
        width = " --width 32" if name.endswith("-ch32") else ""
        location = f" --model-dir {root}" if directory else ""
        raise FileNotFoundError(
            f"Missing {path}. Download {entry['archive']} and run "
            f"mrf-unroll install-model --protocol {preset}{width}{location}"
            f" --source data/{entry['archive']}"
        )
    verify(path, entry["sha256"])
    return path


def verify(path, expected):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def load_model(protocol, directory, device):
    from ._core.denoiser import UnrolledModel

    package = torch.load(
        model_path(protocol.model, directory), map_location="cpu", weights_only=True
    )
    expected = model_info(protocol.model)
    expected.pop("sha256")
    if package["metadata"] != expected:
        raise ValueError(f"Training settings disagree with {protocol.model} checkpoint")
    model = UnrolledModel(package["architecture"])
    model.load_state_dict(package["weights"], strict=True)
    return model.eval().to(device), package["architecture"]
