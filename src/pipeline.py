"""End-to-end offline pipeline: VAD -> speakers -> PhoWhisper -> optional call-center roles.

    python -m src.pipeline recording.wav [--vad silero|energy] [--device auto|cpu|cuda]
        [--stereo-speakers] [--call-center] [--out result.json]

Speakers are neutral labels: A is whoever speaks first, B the other voice.
Agent/customer roles are produced only with --call-center, because the role
classifier was trained on call-center conversations only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from src.audio import SAMPLE_RATE, load_channels, to_mono
from src.device import DEVICE_CHOICES, resolve_device
from src.dialogue import speaker_documents
from src.diarize import MIN_CLUSTER_SECONDS, SAME_SPEAKER_SIMILARITY, Diarization, cluster_two_speakers
from src.role_model import DEFAULT_MODEL_PATH, RoleClassifier, decide_call_center_roles
from src.segmentation import VAD_METHODS, Segment, detect_speech

Progress = Callable[[float, str], None]

CALL_CENTER_NOTE = (
    "Agent/customer roles come from a classifier trained only on synthetic call-center text. "
    "They are meaningless for podcasts, interviews or other conversations. Scores are agent-likeness "
    "probabilities; a small margin means the decision is unreliable."
)


@dataclass
class PipelineOptions:
    vad: str = "silero"
    stereo_speakers: bool = False
    call_center: bool = False
    transcribe: bool = True
    role_model_path: Path = DEFAULT_MODEL_PATH
    min_cluster_seconds: float = MIN_CLUSTER_SECONDS
    same_speaker_similarity: float = SAME_SPEAKER_SIMILARITY


class Models:
    """Lazily loaded models, shared across runs (CLI, evaluation scripts, Streamlit)."""

    def __init__(self, device: str = "auto"):
        self.device = resolve_device(device)
        self._role_classifiers: dict[Path, RoleClassifier] = {}
        self._text_encoders: dict[str, object] = {}

    @cached_property
    def transcriber(self):
        from src.asr import Transcriber

        return Transcriber(self.device)

    @cached_property
    def embedder(self):
        from src.diarize import SpeakerEmbedder

        return SpeakerEmbedder(self.device)

    def text_encoder(self, model_name: str):
        """PhoBERT encoder; use the classifier's `encoder_name` so features match training."""
        from src.role_model import PhoBertEncoder

        if model_name not in self._text_encoders:
            self._text_encoders[model_name] = PhoBertEncoder(self.device, model_name)
        return self._text_encoders[model_name]

    def role_classifier(self, path: Path) -> RoleClassifier:
        path = Path(path)
        if path not in self._role_classifiers:
            self._role_classifiers[path] = RoleClassifier.load(path)
        return self._role_classifiers[path]


def _clip(samples: np.ndarray, segment: Segment) -> np.ndarray:
    return samples[int(segment.start * SAMPLE_RATE) : int(segment.end * SAMPLE_RATE)]


def _stereo_speakers(channels: np.ndarray, vad: str) -> tuple[list[tuple[Segment, int]], Diarization]:
    """Each channel is one speaker: no embeddings or clustering."""
    if channels.shape[0] != 2:
        raise ValueError(f"--stereo-speakers needs a 2-channel file, got {channels.shape[0]} channel(s)")
    tagged = sorted(
        ((segment, channel) for channel in (0, 1) for segment in detect_speech(channels[channel], vad)),
        key=lambda item: item[0].start,
    )
    if not tagged:
        return [], Diarization([], 0, "stereo_channels", warnings=["No speech detected."])
    first_channel = tagged[0][1]
    labels = ["A" if channel == first_channel else "B" for _, channel in tagged]
    warnings = [] if len(set(labels)) == 2 else ["Speech was found on only one channel."]
    return tagged, Diarization(labels, len(set(labels)), "stereo_channels", warnings=warnings)


@dataclass
class Oracle:
    """Ground truth that replaces model outputs, for per-component evaluation (scripts/evaluate_*.py).

    `segments` replace VAD; `speakers` (one per segment) replace WavLM + clustering;
    `texts` (one per segment) replace ASR. A field left as None keeps its model.
    Applies to the mono path only.
    """

    segments: list[Segment] | None = None
    speakers: list[str] | None = None
    texts: list[str] | None = None


def analyze_audio(
    channels: np.ndarray,
    models: Models,
    options: PipelineOptions | None = None,
    progress: Progress | None = None,
    oracle: Oracle | None = None,
) -> dict:
    """Run the pipeline on (channels, samples) audio at 16 kHz and return the JSON-ready result."""
    options = options or PipelineOptions()
    oracle = oracle or Oracle()
    if options.stereo_speakers and oracle != Oracle():
        raise ValueError("oracle inputs apply to the mono path only")
    report = progress or (lambda fraction, message: None)
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name] = round(now - clock, 3)
        clock = now

    if options.stereo_speakers:
        report(0.0, "Detecting speech on each channel")
        tagged, diarization = _stereo_speakers(channels, options.vad)
        segments = [segment for segment, _ in tagged]
        sources = [channels[channel] for _, channel in tagged]
        lap("vad")
    else:
        mono = to_mono(channels)
        report(0.0, f"Detecting speech ({options.vad} VAD)")
        segments = detect_speech(mono, options.vad) if oracle.segments is None else oracle.segments
        sources = [mono] * len(segments)
        tagged = [(segment, None) for segment in segments]
        lap("vad")
        if oracle.speakers is None:
            embeddings = []
            for index, segment in enumerate(segments):
                report(0.05 + 0.25 * index / len(segments), f"Segment {index + 1}/{len(segments)}: speaker embedding")
                embeddings.append(models.embedder.embed(_clip(mono, segment)))
            report(0.3, "Clustering speakers")
            diarization = cluster_two_speakers(
                np.array(embeddings),
                [segment.duration for segment in segments],
                options.min_cluster_seconds,
                options.same_speaker_similarity,
            )
        else:
            diarization = Diarization(list(oracle.speakers), len(set(oracle.speakers)), "oracle")
        lap("speaker_embedding_and_clustering")

    rows = []
    for index, ((segment, channel), source, speaker) in enumerate(
        zip(tagged, sources, diarization.labels, strict=True)
    ):
        text = None
        if oracle.texts is not None:
            text = oracle.texts[index]
        elif options.transcribe:
            report(0.35 + 0.55 * index / len(segments), f"Segment {index + 1}/{len(segments)}: speech recognition")
            text = models.transcriber.transcribe(_clip(source, segment))
        row = {"index": index, "start": round(segment.start, 3), "end": round(segment.end, 3), "speaker": speaker}
        if channel is not None:
            row["channel"] = channel
        row["text"] = text
        rows.append(row)
    if options.transcribe:
        lap("asr")

    speakers = {}
    for row in rows:
        stats = speakers.setdefault(row["speaker"], {"segments": 0, "speech_seconds": 0.0})
        stats["segments"] += 1
        stats["speech_seconds"] = round(stats["speech_seconds"] + row["end"] - row["start"], 3)

    roles = None
    if options.call_center:
        report(0.92, "Call-center role classification")
        roles = call_center_roles(rows, diarization, models, options.role_model_path)
        lap("roles")
    report(1.0, "Done")
    return {
        "audio": {
            "duration_seconds": round(channels.shape[1] / SAMPLE_RATE, 3),
            "sample_rate": SAMPLE_RATE,
            "channels": int(channels.shape[0]),
            "mode": "stereo_speakers" if options.stereo_speakers else "mono_mix",
        },
        "device": models.device,
        "vad": options.vad,
        "diarization": {
            "method": diarization.method,
            "num_speakers": diarization.num_speakers,
            "centroid_similarity": diarization.centroid_similarity,
            "warnings": diarization.warnings,
        },
        "speakers": speakers,
        "segments": rows,
        "roles": roles,
        "timings_seconds": timings,
    }


def call_center_roles(rows: list[dict], diarization: Diarization, models: Models, model_path: Path) -> dict:
    """Agent/customer decision for exactly two transcribed speakers, with raw scores and margin."""
    result = {"mode": "call_center", "note": CALL_CENTER_NOTE, "scores": None, "roles": None, "margin": None}
    if any(row["text"] is None for row in rows):
        return result | {"status": "unavailable", "reason": "roles need transcripts (ASR was skipped)"}
    documents = speaker_documents((row["speaker"], row["text"]) for row in rows)
    if diarization.num_speakers != 2 or len(documents) != 2:
        return result | {
            "status": "unavailable",
            "reason": f"roles need two speakers with transcribed speech; found {len(documents)}",
        }
    classifier = models.role_classifier(model_path)
    encoder = models.text_encoder(classifier.encoder_name) if classifier.needs_encoder else None
    probabilities = classifier.agent_probabilities(list(documents.values()), encoder)
    decision = decide_call_center_roles(
        {speaker: round(float(p), 4) for speaker, p in zip(documents, probabilities, strict=True)}
    )
    return result | {
        "status": "ok",
        "scores": dict(sorted(decision.scores.items())),
        "roles": dict(sorted(decision.roles.items())),
        "margin": round(decision.margin, 4),
    }


def analyze_file(
    path: str | Path, models: Models, options: PipelineOptions | None = None, progress: Progress | None = None
) -> dict:
    result = analyze_audio(load_channels(path), models, options, progress)
    result["audio"] = {"path": str(path), **result["audio"]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", help="WAV/FLAC/OGG/MP3 file (any sample rate; converted to 16 kHz)")
    parser.add_argument("--vad", choices=VAD_METHODS, default="silero")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument(
        "--stereo-speakers", action="store_true", help="the file has 2 channels, one speaker per channel"
    )
    parser.add_argument("--call-center", action="store_true", help="also classify agent/customer roles")
    parser.add_argument("--no-asr", action="store_true", help="skip speech recognition (speakers only)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="trained role classifier")
    parser.add_argument("--out", help="write JSON here instead of stdout")
    args = parser.parse_args()

    options = PipelineOptions(
        vad=args.vad,
        stereo_speakers=args.stereo_speakers,
        call_center=args.call_center,
        transcribe=not args.no_asr,
        role_model_path=Path(args.model),
    )
    result = analyze_file(
        args.audio,
        Models(args.device),
        options,
        lambda fraction, message: print(f"[{fraction:4.0%}] {message}", file=sys.stderr),
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
