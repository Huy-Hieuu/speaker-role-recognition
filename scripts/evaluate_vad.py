"""VAD alone: detected speech vs the reference speech timestamps of labeled audio.

    python -m scripts.evaluate_vad [data/demo_audio | my_labels.json ...] [--vad silero energy]

Input is the mono audio (`audio` in labels.json); reference speech is the union of
the labeled segments. Frames are 10 ms. Reports frame precision/recall/F1, miss rate
(missed speech / reference speech), false-alarm rate (false speech / reference
non-speech) and boundary error: for each reference speech region start (end), the
distance to the nearest detected start (end). Writes outputs/eval/vad/results.json.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np

from src.audio import SAMPLE_RATE, load_mono
from src.evaluation import load_labels, require_label_files, write_results
from src.metrics import FRAME_SECONDS, boundary_errors_ms, detection_rates, speech_regions, vad_frame_counts
from src.segmentation import VAD_METHODS, detect_speech


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["data/demo_audio"])
    parser.add_argument("--vad", nargs="+", choices=VAD_METHODS, default=list(VAD_METHODS))
    parser.add_argument("--out", default="outputs/eval/vad/results.json")
    args = parser.parse_args()

    files = require_label_files(args.paths)
    audio = {path: load_mono(load_labels(path)["audio_path"]) for path in files}
    summary = {"files": len(files), "frame_seconds": FRAME_SECONDS, "results": {}}
    for method in args.vad:
        per_file, counts, errors = (
            [],
            dict.fromkeys(("true_positive", "false_positive", "false_negative", "true_negative"), 0),
            [],
        )
        for path, samples in audio.items():
            reference = load_labels(path)["segments"]
            hypothesis = [asdict(segment) for segment in detect_speech(samples, method)]
            file_counts = vad_frame_counts(reference, hypothesis, len(samples) / SAMPLE_RATE)
            file_errors = boundary_errors_ms(reference, hypothesis)
            counts = {key: counts[key] + file_counts[key] for key in counts}
            errors += file_errors
            per_file.append(
                {
                    "labels": str(path),
                    "reference_regions": len(speech_regions(reference)),
                    "detected_regions": len(speech_regions(hypothesis)),
                    **detection_rates(file_counts),
                    "mean_boundary_error_ms": float(np.mean(file_errors)) if file_errors else None,
                }
            )
        summary["results"][method] = {
            **detection_rates(counts),
            "frames": counts,
            "boundaries": len(errors),
            "mean_boundary_error_ms": float(np.mean(errors)) if errors else None,
            "median_boundary_error_ms": float(np.median(errors)) if errors else None,
            "p90_boundary_error_ms": float(np.percentile(errors, 90)) if errors else None,
            "reference_regions": sum(f["reference_regions"] for f in per_file),
            "detected_regions": sum(f["detected_regions"] for f in per_file),
            "per_file": per_file,
        }

    print(f"{len(files)} labeled file(s), {FRAME_SECONDS * 1000:.0f} ms frames")
    print(
        "| VAD | frame F1 | precision | recall | miss rate | false-alarm rate "
        "| boundary error mean / median / p90 | regions ref / detected |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for method, r in summary["results"].items():
        boundary = (
            f"{r['mean_boundary_error_ms']:.0f} / {r['median_boundary_error_ms']:.0f} "
            f"/ {r['p90_boundary_error_ms']:.0f} ms"
            if r["boundaries"]
            else "n/a"
        )
        print(
            f"| {method} | {r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['miss_rate']:.1%} "
            f"| {r['false_alarm_rate']:.1%} | {boundary} | {r['reference_regions']} / {r['detected_regions']} |"
        )
    write_results(args.out, summary)


if __name__ == "__main__":
    main()
