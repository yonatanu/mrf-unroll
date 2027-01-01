"""Persistent TorchInductor and compiler artifact caches."""

import hashlib
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

logger = logging.getLogger(__name__)


def _cache_directory(root, architecture, matrix, device):
    settings = {
        "architecture": architecture,
        "matrix": matrix,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
    }
    record = json.dumps(settings, sort_keys=True, indent=2)
    key = hashlib.sha256(record.encode()).hexdigest()[:16]
    cache = Path(root).expanduser() / key
    (cache / "inductor").mkdir(parents=True, exist_ok=True)
    (cache / "info.json").write_text(record)
    return cache


def load_mega_cache(cache_dir: Path) -> bool:
    path = cache_dir / "mega_cache.bin"
    if not path.exists():
        return False
    try:
        if torch.compiler.load_cache_artifacts(path.read_bytes()) is None:
            logger.warning(f"Could not restore compiler artifacts from {path}")
            return False
        logger.debug(f"Loaded compile cache artifacts from {path}")
        return True
    except Exception as exc:
        logger.warning(f"Failed to load compile cache artifacts ({exc}); recompiling")
        return False


def save_mega_cache(cache_dir: Path) -> None:
    try:
        artifacts = torch.compiler.save_cache_artifacts()
        if artifacts is None:
            return
        path = cache_dir / "mega_cache.bin"
        with TemporaryDirectory(dir=cache_dir) as staging:
            tmp = Path(staging) / path.name
            tmp.write_bytes(artifacts[0])
            tmp.replace(path)
        logger.debug(f"Saved compile cache artifacts to {path}")
    except Exception as exc:
        logger.warning(f"Failed to save compile cache artifacts: {exc}")


@contextmanager
def compile_denoiser(model, architecture, matrix, device, directory, enabled):
    if not enabled:
        yield False
        return
    cache = _cache_directory(directory, architecture, matrix, device)
    previous = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    try:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
        hit = load_mega_cache(cache)
        model.denoiser.model = torch.compile(
            model.denoiser.model, fullgraph=True, dynamic=False
        )
        yield hit
        if not hit:
            save_mega_cache(cache)
    finally:
        if previous is None:
            os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        else:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = previous
