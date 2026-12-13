"""Speaker clustering alone: Ward clustering on reference segments (no VAD errors).

    python -m scripts.evaluate_clustering [data/demo_audio | my_labels.json ...] [--vivos-conversations 50]

Two test sets, both with oracle segment times instead of VAD output:
  labeled audio   the pipeline runs with the reference segments of each labels.json
                  (WavLM embeds each reference segment, then cluster_two_speakers).
  VIVOS           two-speaker conversations built from real VIVOS test speakers:
                  2 random speakers, --turns utterances each, alternating, 0.5 s
                  apart. The cached utterance x-vectors of scripts.evaluate_speaker
                  are the embeddings, which equals embedding the cut segments.
Reports the confusion part of DER (miss and false alarm are zero because the segments
are the reference), cluster purity and coverage, segment accuracy (scripts.evaluate_mono's
measure) and how often clustering reported one speaker. Writes outputs/eval/cluster/results.json.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from scripts.evaluate_speaker import EMBEDDING_CACHE
from src.audio import load_channels
from src.device import DEVICE_CHOICES
from src.diarize import cluster_two_speakers
from src.evaluation import load_labels, reference_oracle, require_label_files, score_diarization, write_results
from src.metrics import diarization_error, pooled_diarization_error, purity_coverage
from src.pipeline import Models, PipelineOptions, analyze_audio
from src.vivos import vivos_embeddings

GAP_SECONDS = 0.5


def score(name: str, reference: list[dict], hypothesis: list[dict], num_speakers: int) -> dict:
    segments = score_diarization(hypothesis, reference)
    return {
        "name": name,
        "num_speakers": num_speakers,
        **diarization_error(reference, hypothesis),
        **purity_coverage(reference, hypothesis),
        "segments": segments["segments"],
        "segments_correct": segments.get("correct", 0),
    }


def vivos_conversations(data: dict, count: int, turns: int, seed: int) -> list[tuple[list[dict], list[int]]]:
    """(reference segments, utterance indices) for `count` two-speaker conversations."""
    rng = np.random.default_rng(seed)
    by_speaker = defaultdict(list)
    for index, speaker in enumerate(data["speaker"]):
        by_speaker[speaker].append(index)
    eligible = sorted(s for s, indices in by_speaker.items() if len(indices) >= turns)
    conversations = []
    for _ in range(count):
        pair = rng.choice(eligible, 2, replace=False)
        picks = {s: rng.choice(by_speaker[s], turns, replace=False) for s in pair}
        cursor, segments, indices = 0.0, [], []
        for turn in range(2 * turns):
            speaker = pair[turn % 2]
            index = int(picks[speaker][turn // 2])
            end = cursor + data["seconds"][index]
            segments.append({"start": round(cursor, 3), "end": round(end, 3), "speaker": str(speaker)})
            indices.append(index)
            cursor = end + GAP_SECONDS
        conversations.append((segments, indices))
    return conversations


def summarize(per_item: list[dict]) -> dict:
    segments = sum(r["segments"] for r in per_item)
    return {
        "conversations": len(per_item),
        **pooled_diarization_error(per_item),
        "mean_purity": float(np.mean([r["purity"] for r in per_item])),
        "mean_coverage": float(np.mean([r["coverage"] for r in per_item])),
        "segments": segments,
        "segment_accuracy": sum(r["segments_correct"] for r in per_item) / segments if segments else None,
        "one_speaker_reported": sum(r["num_speakers"] < 2 for r in per_item),
        "per_conversation": per_item,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["data/demo_audio"])
    parser.add_argument("--vivos-conversations", type=int, default=50, help="0 skips the VIVOS set")
    parser.add_argument("--turns", type=int, default=5, help="utterances per speaker in a VIVOS conversation")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--out", default="outputs/eval/cluster/results.json")
    args = parser.parse_args()

    models = Models(args.device)
    results = {}
    per_file = []
    for path in require_label_files(args.paths):
        labels = load_labels(path)
        result = analyze_audio(
            load_channels(labels["audio_path"]),
            models,
            PipelineOptions(transcribe=False),
            oracle=reference_oracle(labels, ("vad",)),
        )
        per_file.append(score(str(path), labels["segments"], result["segments"], result["diarization"]["num_speakers"]))
    results["labeled_audio"] = summarize(per_file)

    if args.vivos_conversations:
        data = vivos_embeddings(models.embedder, EMBEDDING_CACHE)
        per_conversation = []
        for segments, indices in vivos_conversations(data, args.vivos_conversations, args.turns, args.seed):
            diarization = cluster_two_speakers(data["embeddings"][indices], [s["end"] - s["start"] for s in segments])
            hypothesis = [s | {"speaker": label} for s, label in zip(segments, diarization.labels, strict=True)]
            name = " vs ".join(dict.fromkeys(s["speaker"] for s in segments))
            per_conversation.append(score(name, segments, hypothesis, diarization.num_speakers))
        results["vivos"] = summarize(per_conversation)

    summary = {"device": models.device, "oracle": "reference segment times (no VAD)", "results": results}
    print(
        "| test set | conversations | confusion (DER) | mean purity | mean coverage | segment accuracy | one speaker |"
    )
    print("|---|---|---|---|---|---|---|")
    for name, r in results.items():
        print(
            f"| {name} | {r['conversations']} | {r['confusion']:.2%} | {r['mean_purity']:.3f} "
            f"| {r['mean_coverage']:.3f} | {r['segment_accuracy']:.1%} "
            f"| {r['one_speaker_reported']}/{r['conversations']} |"
        )
    write_results(args.out, summary)


if __name__ == "__main__":
    main()
