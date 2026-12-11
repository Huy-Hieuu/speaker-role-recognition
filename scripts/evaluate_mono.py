"""Speaker separation on single-channel labeled audio (VAD -> WavLM -> clustering).

    python -m scripts.evaluate_mono [data/demo_audio | my_labels.json ...] [--vad silero energy]

Accepts generated demo folders or your own labeled recordings (see the labels
format in src/evaluation.py). Each detected segment takes the reference speaker
it overlaps most; accuracy uses the best A/B -> reference speaker mapping per
file. Balanced accuracy averages per-speaker recall; the majority baseline is
the accuracy of labeling every segment with the most frequent speaker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.device import DEVICE_CHOICES
from src.evaluation import find_label_files, load_labels, score_diarization
from src.pipeline import Models, PipelineOptions, analyze_file
from src.segmentation import VAD_METHODS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["data/demo_audio"])
    parser.add_argument("--vad", nargs="+", choices=VAD_METHODS, default=list(VAD_METHODS))
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--out", default="outputs/eval_mono.json")
    args = parser.parse_args()

    files = find_label_files(args.paths)
    if not files:
        raise SystemExit(f"no labels.json under {args.paths}; run: python -m scripts.make_demo_audio")
    models = Models(args.device)
    summary = {"files": len(files), "device": models.device, "results": {}}
    print(f"{len(files)} labeled file(s), device={models.device}")
    print("| VAD | segments correct | accuracy | balanced accuracy | majority baseline | files fully correct |")
    print("|---|---|---|---|---|---|")
    for vad in args.vad:
        per_file = []
        for path in files:
            labels = load_labels(path)
            result = analyze_file(labels["audio_path"], models, PipelineOptions(vad=vad, transcribe=False))
            score = score_diarization(result["segments"], labels["segments"])
            per_file.append({"labels": str(path), "num_speakers": result["diarization"]["num_speakers"], **score})
        segments = sum(f["segments"] for f in per_file)
        correct = sum(f.get("correct", 0) for f in per_file)
        scored = [f for f in per_file if f["segments"]]
        balanced = sum(f["balanced_accuracy"] for f in scored) / len(scored) if scored else 0.0
        majority = sum(f["majority_baseline"] * f["segments"] for f in scored) / segments if segments else 0.0
        perfect = sum(f["segments"] > 0 and f["correct"] == f["segments"] for f in per_file)
        summary["results"][vad] = {
            "segments": segments,
            "correct": correct,
            "accuracy": round(correct / segments, 4) if segments else None,
            "mean_balanced_accuracy": round(balanced, 4),
            "majority_baseline": round(majority, 4),
            "files_fully_correct": perfect,
            "per_file": per_file,
        }
        accuracy = f"{correct / segments:.1%}" if segments else "n/a"
        print(
            f"| {vad} | {correct}/{segments} | {accuracy} | {balanced:.1%} | {majority:.1%} | {perfect}/{len(files)} |"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
