"""Resolve a calibration device to its array backend."""

import numpy as np


def backend(device):
    import torch

    device = torch.device(device)
    if device.type == "cpu":
        return np
    if device.type != "cuda":
        raise ValueError(f"Unknown device {device}")
    import cupy

    return cupy
