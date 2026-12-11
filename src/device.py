"""Torch device selection shared by every model."""

from __future__ import annotations

DEVICE_CHOICES = ("auto", "cpu", "cuda")

# PhoWhisper-tiny, WavLM-base-plus-sv and PhoBERT-base-v2 together need well under 2 GiB.
MIN_FREE_GPU_BYTES = 2 * 1024**3


def resolve_device(choice: str = "auto") -> str:
    """`auto` uses CUDA only when a GPU with at least 2 GiB free memory is visible."""
    import torch

    if choice not in DEVICE_CHOICES:
        raise ValueError(f"unknown device {choice!r}; choose from {DEVICE_CHOICES}")
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        return "cuda"
    if torch.cuda.is_available():
        try:
            free, _ = torch.cuda.mem_get_info()
        except RuntimeError:
            return "cpu"
        if free >= MIN_FREE_GPU_BYTES:
            return "cuda"
    return "cpu"
