"""Shared evaluation owners: labeled audio, oracle inputs, role-pick scoring, diarization scoring.

Labeled audio is a JSON file (`labels.json`) next to the audio:
    {"audio": "mix.wav",                         # path relative to the JSON file
     "segments": [{"start": 0.3, "end": 2.1, "speaker": "host", "text": "..."}, ...],
     "stereo_audio": "stereo.wav",               # optional: one speaker per channel
     "stereo_channels": ["agent", "customer"]}   # optional: speaker of channel 0, 1
`text` is optional; speaker names are free-form. Generated demo audio uses this format.
Every per-component evaluation (scripts/evaluate_*.py) reads this one format; its
segments are the ground truth that `reference_oracle` feeds to the pipeline in place
of a model's output.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.dialogue import SpeakerDocument, speaker_documents
from src.pipeline import Models, Oracle, PipelineOptions, analyze_file
from src.role_model import RoleClassifier, decide_call_center_roles
from src.role_rules import rule_score
from src.segmentation import Segment

Scorer = Callable[[list[SpeakerDocument]], list[float]]


def find_label_files(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for path in map(Path, paths):
        found += sorted(path.rglob("labels.json")) if path.is_dir() else [path]
    return found


def load_labels(path: Path) -> dict:
    labels = json.loads(Path(path).read_text(encoding="utf-8"))
    labels["path"] = str(path)
    labels["audio_path"] = str(Path(path).parent / labels["audio"])
    if labels.get("stereo_audio"):
        labels["stereo_audio_path"] = str(Path(path).parent / labels["stereo_audio"])
    return labels


def reference_documents(labels: dict) -> dict[str, SpeakerDocument]:
    return speaker_documents((s["speaker"], s.get("text", "")) for s in labels["segments"])


def require_label_files(paths: list[str]) -> list[Path]:
    files = find_label_files(paths)
    if not files:
        raise SystemExit(f"no labels.json under {paths}; run: python -m scripts.make_demo_audio --n 16")
    return files


def write_results(path: str | Path, results: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}")


ORACLE_COMPONENTS = ("vad", "speakers", "asr")


def reference_oracle(labels: dict, components: tuple[str, ...]) -> Oracle:
    """Ground truth from `labels` that replaces the given components' outputs.

    `vad` -> reference segment times, `speakers` -> reference speaker names,
    `asr` -> reference texts. `speakers` and `asr` are per reference segment, so they need `vad`.
    """
    unknown = set(components) - set(ORACLE_COMPONENTS)
    if unknown or (components and "vad" not in components):
        raise ValueError(f"oracle components must include 'vad' and come from {ORACLE_COMPONENTS}; got {components}")
    segments = sorted(labels["segments"], key=lambda s: s["start"])
    return Oracle(
        segments=[Segment(s["start"], s["end"]) for s in segments] if "vad" in components else None,
        speakers=[s["speaker"] for s in segments] if "speakers" in components else None,
        texts=[s.get("text", "") for s in segments] if "asr" in components else None,
    )


def rule_scorer(documents: list[SpeakerDocument]) -> list[float]:
    return [rule_score(document) for document in documents]


def model_scorer(classifier: RoleClassifier, encoder) -> Scorer:
    return lambda documents: list(map(float, classifier.agent_probabilities(documents, encoder)))


class CachedEncoder:
    """Memoizes PhoBERT document embeddings so repeated scorers encode each text once."""

    def __init__(self, encoder):
        self._encoder = encoder
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._cache[text] = self._encoder.encode(text)
        return self._cache[text]


def agent_pick_accuracy(conversations: list[dict[str, SpeakerDocument]], scorer: Scorer) -> dict:
    """Share of conversations whose 'agent' document gets the higher agent score.

    Margin is |s_agent - s_customer| in the scorer's own units (rule score or probability).
    Conversations without text for both roles are counted as skipped.
    """
    correct, margins, skipped = 0, [], 0
    for documents in conversations:
        if set(documents) != {"agent", "customer"}:
            skipped += 1
            continue
        scores = scorer(list(documents.values()))
        decision = decide_call_center_roles(dict(zip(documents, scores, strict=True)))
        correct += decision.roles["agent"] == "agent"
        margins.append(decision.margin)
    total = len(margins)
    return {
        "conversations": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else None,
        "mean_margin": round(float(np.mean(margins)), 4) if total else None,
        "min_margin": round(float(np.min(margins)), 4) if total else None,
        "skipped": skipped,
    }


def asr_utterances(labels: dict, models: Models, vad: str) -> list[tuple[str, str]]:
    """Transcribe the separated stereo file; return time-ordered (true role, ASR text) pairs."""
    result = analyze_file(labels["stereo_audio_path"], models, PipelineOptions(vad=vad, stereo_speakers=True))
    channels = labels["stereo_channels"]
    return [(channels[row["channel"]], row["text"]) for row in result["segments"]]


def load_asr_documents(
    label_files: list[Path], models: Models, vad: str, cache: Path
) -> dict[str, dict[str, SpeakerDocument]]:
    """ASR role documents per labeled conversation; transcripts are cached as JSON so the
    robustness and ablation scripts share one ASR run."""
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    changed = False
    for path in label_files:
        key = f"{path}|{vad}"
        if key not in cached:
            cached[key] = asr_utterances(load_labels(path), models, vad)
            changed = True
            print(f"transcribed {path}")
    if changed:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(cached, ensure_ascii=False, indent=1), encoding="utf-8")
    return {str(path): speaker_documents(map(tuple, cached[f"{path}|{vad}"])) for path in label_files}


def score_diarization(hypothesis: list[dict], reference: list[dict]) -> dict:
    """Segment-level speaker accuracy under the best mapping of hypothesis labels to reference speakers.

    Each hypothesis segment takes the reference speaker it overlaps most; segments with
    no reference overlap are counted as `unmatched` and excluded.
    """
    pairs = []
    unmatched = 0
    for row in hypothesis:
        overlap: Counter = Counter()
        for ref in reference:
            seconds = min(row["end"], ref["end"]) - max(row["start"], ref["start"])
            if seconds > 0:
                overlap[ref["speaker"]] += seconds
        if overlap:
            pairs.append((row["speaker"], overlap.most_common(1)[0][0]))
        else:
            unmatched += 1
    if not pairs:
        return {"segments": 0, "unmatched": unmatched, "accuracy": None, "balanced_accuracy": None}
    hyp_labels = sorted({h for h, _ in pairs})
    ref_labels = sorted({r for _, r in pairs} | {s["speaker"] for s in reference})
    candidates = (
        itertools.permutations(ref_labels, len(hyp_labels))
        if len(hyp_labels) <= len(ref_labels)
        else itertools.product(ref_labels, repeat=len(hyp_labels))
    )
    best = max(
        (dict(zip(hyp_labels, mapped, strict=True)) for mapped in candidates),
        key=lambda mapping: sum(mapping[h] == r for h, r in pairs),
    )
    correct = sum(best[h] == r for h, r in pairs)
    ref_counts = Counter(r for _, r in pairs)
    recalls = [sum(best[h] == r == label for h, r in pairs) / count for label, count in ref_counts.items()]
    return {
        "segments": len(pairs),
        "unmatched": unmatched,
        "correct": correct,
        "accuracy": round(correct / len(pairs), 4),
        "balanced_accuracy": round(float(np.mean(recalls)), 4),
        "majority_baseline": round(max(ref_counts.values()) / len(pairs), 4),
        "mapping": best,
    }
