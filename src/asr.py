"""Vietnamese speech recognition with PhoWhisper."""

from __future__ import annotations

import numpy as np

from src.audio import SAMPLE_RATE

ASR_MODEL = "vinai/PhoWhisper-tiny"

# Whisper hallucinates on near-empty input; skip anything shorter than this.
MIN_ASR_SECONDS = 0.2


class Transcriber:
    def __init__(self, device: str = "cpu", model_name: str = ASR_MODEL):
        from transformers import pipeline

        self.model_name = model_name
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=device,
            chunk_length_s=30,
        )

    def transcribe(self, samples: np.ndarray) -> str:
        if len(samples) < MIN_ASR_SECONDS * SAMPLE_RATE:
            return ""
        result = self._pipe(
            {"raw": np.ascontiguousarray(samples, dtype=np.float32), "sampling_rate": SAMPLE_RATE},
            generate_kwargs={"language": "vi", "task": "transcribe"},
        )
        return result["text"].strip()
