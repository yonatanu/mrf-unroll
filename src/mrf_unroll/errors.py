"""Actionable errors in the local reconstruction environment."""

import torch


class SetupError(RuntimeError):
    """An unavailable device or external reconstruction dependency."""


def cuda_device(device):
    try:
        device = torch.device(device)
    except RuntimeError as error:
        raise SetupError(f"Invalid device {device!r}. Use --device cuda:0.") from error
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SetupError(
            "No usable CUDA GPU. Request a GPU and check the NVIDIA driver"
            " and PyTorch installation."
        )
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise SetupError(
            f"{device} is unavailable. Choose a visible CUDA device with --device."
        )
    return device
