"""Voice activity detection: energy (numpy only) and Silero VAD."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.audio import SAMPLE_RATE

VAD_METHODS = ("silero", "energy")

# Peak RMS below this (about -80 dBFS) is treated as digital silence.
SILENCE_RMS = 1e-4


@dataclass(frozen=True)
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def energy_vad(
    samples: np.ndarray,
    window_s: float = 0.025,
    hop_s: float = 0.010,
    threshold_db: float = 30.0,
    min_gap_s: float = 0.300,
    min_speech_s: float = 0.100,
) -> list[Segment]:
    """Frames whose RMS is within `threshold_db` of the loudest frame count as speech.

    Speech runs separated by less than `min_gap_s` are joined; runs shorter than
    `min_speech_s` after joining are dropped as clicks.
    """
    window = int(window_s * SAMPLE_RATE)
    hop = int(hop_s * SAMPLE_RATE)
    if len(samples) < window:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(samples, window)[::hop]
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak = rms.max()
    if peak < SILENCE_RMS:
        return []
    active = 20 * np.log10(np.maximum(rms, 1e-12) / peak) >= -threshold_db

    duration = len(samples) / SAMPLE_RATE
    runs: list[list[float]] = []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], active.astype(np.int8), [0]))))
    for first, stop in zip(edges[::2], edges[1::2], strict=True):
        start = first * hop_s
        end = min((stop - 1) * hop_s + window_s, duration)
        if runs and start - runs[-1][1] < min_gap_s:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    return [Segment(round(s, 3), round(e, 3)) for s, e in runs if e - s >= min_speech_s]


@lru_cache(maxsize=1)
def _silero_model():
    from silero_vad import load_silero_vad

    return load_silero_vad()


def silero_vad(samples: np.ndarray, min_silence_ms: int = 250, speech_pad_ms: int = 60) -> list[Segment]:
    """Silero VAD (CPU, bundled weights, no token needed)."""
    import torch
    from silero_vad import get_speech_timestamps

    if len(samples) == 0 or np.abs(samples).max() < SILENCE_RMS:
        return []
    stamps = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)),
        _silero_model(),
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
    )
    return [Segment(round(s["start"] / SAMPLE_RATE, 3), round(s["end"] / SAMPLE_RATE, 3)) for s in stamps]


def detect_speech(samples: np.ndarray, method: str = "silero") -> list[Segment]:
    if method == "silero":
        return silero_vad(samples)
    if method == "energy":
        return energy_vad(samples)
    raise ValueError(f"unknown VAD method {method!r}; choose from {VAD_METHODS}")
