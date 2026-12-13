"""Torch device selection shared by the local model clients."""

import torch


def select_device(allow_mps: bool = True) -> str:
    """Select the best available torch device.

    Args:
        allow_mps: Whether Apple's Metal (MPS) backend may be chosen when CUDA
            is unavailable.

    Returns:
        "cuda" if available, otherwise "mps" when allowed and available,
        otherwise "cpu".
    """
    if torch.cuda.is_available():
        return "cuda"
    if allow_mps and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cuda_devices() -> list[str]:
    """Name every CUDA device this process can see.

    ``CUDA_VISIBLE_DEVICES`` limits which devices are visible.

    Returns:
        Names such as ``"cuda:0"``, or an empty list when CUDA is unavailable.
    """
    if not torch.cuda.is_available():
        return []
    return [f"cuda:{index}" for index in range(torch.cuda.device_count())]
