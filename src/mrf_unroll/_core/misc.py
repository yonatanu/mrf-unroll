import gc
import logging
import random
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

progress = logging.getLogger("mrf_unroll.progress")
STAGES = {
    "archive_read": "Reading scanner file",
    "trajectory_pairing": "Pairing spiral arms",
    "compression": "Compressing coils",
    "centering": "Centering the field of view",
    "motion_correction": "Correcting motion",
    "receive_maps": "Estimating coil sensitivities",
    "field_maps": "Estimating B0 and B1",
    "load": "Loading reconstruction inputs",
    "igrog": "Gridding with iGROG",
    "dcf": "Preparing density compensation",
    "encoding": "Building the encoding operator",
    "initialization": "Computing the adjoint",
    "unroll": "Reconstructing (5 updates)",
    "maps": "Fitting T1, T2 and PD",
    "save": "Saving results",
    "save_acquisition": "Saving acquired data",
    "save_calibration": "Saving reconstruction inputs",
}


@contextmanager
def timed(stages, name, device=None):
    """Record wall seconds for a stage, waiting for CUDA work on the given device."""
    if stages is None:
        yield
        return
    if name in STAGES:
        progress.info("%s …", STAGES[name])
    start = perf_counter()
    yield
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    stages[name] = round(perf_counter() - start, 3)


def clean_cache(*, clear_cupy=False):
    """Optionally release CuPy FFT workspaces and pool blocks on the current GPU."""
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    if clear_cupy:
        import cupy

        torch.cuda.synchronize()
        # FFT plans can keep split pool blocks live after calibration.
        cupy.fft.config.get_plan_cache().clear()
        cupy.get_default_memory_pool().free_all_blocks()


def complex_to_channels(complex_tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Split a complex tensor into concatenated real/imag channels along dim."""
    return torch.cat((complex_tensor.real, complex_tensor.imag), dim=dim)


def channels_to_complex(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Inverse of complex_to_channels: first half real, second half imag."""
    real, imag = tensor.chunk(2, dim=dim)
    return real + 1j * imag


@contextmanager
def reconstruction_seed(seed, device):
    """Restore the caller's random streams after scan-specific calibration."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[device]):
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
