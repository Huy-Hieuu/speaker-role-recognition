"""Audio loading: every pipeline input becomes float32 at 16 kHz."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000


def resample(samples: np.ndarray, source_rate: int) -> np.ndarray:
    """Resample along the first axis to SAMPLE_RATE."""
    if source_rate == SAMPLE_RATE:
        return samples.astype(np.float32, copy=False)
    divisor = np.gcd(source_rate, SAMPLE_RATE)
    return resample_poly(samples, SAMPLE_RATE // divisor, source_rate // divisor, axis=0).astype(np.float32)


def load_channels(source: str | Path | BinaryIO) -> np.ndarray:
    """Return a (channels, samples) float32 array at 16 kHz from a path or file object."""
    samples, rate = sf.read(str(source) if isinstance(source, Path) else source, dtype="float32", always_2d=True)
    return resample(samples, rate).T.copy()


def to_mono(channels: np.ndarray) -> np.ndarray:
    """Average channels into one mono track."""
    if channels.ndim == 1:
        return channels.astype(np.float32, copy=False)
    return channels.mean(axis=0).astype(np.float32)


def load_mono(path: str | Path) -> np.ndarray:
    return to_mono(load_channels(path))


def write_wav(path: str | Path, samples: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    """Write mono (samples,) or multi-channel (channels, samples) audio as 16-bit WAV."""
    data = samples.T if samples.ndim == 2 else samples
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(data, -1.0, 1.0), rate, subtype="PCM_16")
