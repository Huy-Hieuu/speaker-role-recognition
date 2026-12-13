"""End-to-end evaluation with error attribution: replace one model at a time with ground truth.

    python -m scripts.evaluate_e2e [data/demo_audio | my_labels.json ...] [--vad silero] [--device auto]

Rows (each adds one oracle to the row above it):
  system              the full pipeline in call-center mode (VAD -> WavLM + clustering -> ASR -> roles)
  oracle VAD          reference segment times replace VAD
  + oracle speakers   reference speakers also replace WavLM + clustering
  + oracle ASR        reference texts also replace PhoWhisper (only the role classifier is left)
Per row: role accuracy (the conversation is correct when the hypothesis speaker mapped to
the reference `agent` gets the agent role; roles that are unavailable count as wrong), DER
with its parts (miss + false alarm come from VAD, confusion from WavLM + clustering) and
conversation-level WER. The change from one row to the next is the error that the
replaced model causes. Speaker names in labels.json must be `agent` and `customer`.
Writes outputs/eval/e2e/results.json.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from scripts.evaluate_asr import joined
from src.audio import load_channels
from src.device import DEVICE_CHOICES
from src.evaluation import load_labels, reference_oracle, require_label_files, write_results
from src.metrics import diarization_error, pooled_diarization_error, text_errors
from src.pipeline import Models, PipelineOptions, analyze_audio
from src.role_model import DEFAULT_MODEL_PATH
from src.segmentation import VAD_METHODS

ROWS = (
    ("system", ()),
    ("oracle VAD", ("vad",)),
    ("+ oracle speakers", ("vad", "speakers")),
    ("+ oracle ASR", ("vad", "speakers", "asr")),
)


def role_correct(roles: dict, mapping: dict[str, str]) -> bool:
    """True when the speaker given the agent role is the reference agent."""
    if roles["status"] != "ok":
        return False
    agent = next(speaker for speaker, role in roles["roles"].items() if role == "agent")
    return mapping.get(agent) == "agent"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["data/demo_audio"])
    parser.add_argument("--vad", choices=VAD_METHODS, default="silero")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--out", default="outputs/eval/e2e/results.json")
    args = parser.parse_args()

    files = require_label_files(args.paths)
    models = Models(args.device)
    options = PipelineOptions(vad=args.vad, call_center=True, role_model_path=Path(args.model))
    per_row = {name: [] for name, _ in ROWS}
    for path in files:
        labels = load_labels(path)
        channels = load_channels(labels["audio_path"])
        for name, components in ROWS:
            oracle = reference_oracle(labels, components) if components else None
            result = analyze_audio(channels, models, options, oracle=oracle)
            der = diarization_error(labels["segments"], result["segments"])
            per_row[name].append(
                {
                    "labels": str(path),
                    "role_correct": role_correct(result["roles"], der["mapping"]),
                    "roles": result["roles"]["roles"],
                    "roles_status": result["roles"]["status"],
                    "num_speakers": result["diarization"]["num_speakers"],
                    **der,
                    "reference_text": joined(labels["segments"]),
                    "hypothesis_text": joined(result["segments"]),
                }
            )
        print(f"scored {path}")

    rows = []
    for name, components in ROWS:
        items = per_row[name]
        correct = sum(item["role_correct"] for item in items)
        rows.append(
            {
                "row": name,
                "oracle": list(components),
                "conversations": len(items),
                "role_correct": correct,
                "role_accuracy": correct / len(items),
                "roles_unavailable": sum(item["roles_status"] != "ok" for item in items),
                **pooled_diarization_error(items),
                **{
                    key: value
                    for key, value in text_errors(
                        [i["reference_text"] for i in items], [i["hypothesis_text"] for i in items]
                    ).items()
                    if key in ("wer", "cer")
                },
                "per_file": items,
            }
        )
    for previous, row in itertools.pairwise(rows):
        row["role_accuracy_gain"] = row["role_accuracy"] - previous["role_accuracy"]
        row["der_drop"] = previous["der"] - row["der"]
        row["wer_drop"] = previous["wer"] - row["wer"]

    summary = {"files": len(files), "vad": args.vad, "device": models.device, "model": args.model, "rows": rows}
    print(f"{len(files)} labeled conversation(s), VAD={args.vad}, device={models.device}")
    print(
        "| row | role accuracy | DER | miss | false alarm | confusion | WER "
        "| role accuracy gain | DER drop | WER drop |\n|---|---|---|---|---|---|---|---|---|---|"
    )
    for row in rows:
        gains = (
            f"{row['role_accuracy_gain']:+.1%} | {row['der_drop']:+.2%} | {row['wer_drop']:+.2%}"
            if "der_drop" in row
            else "- | - | -"
        )
        print(
            f"| {row['row']} | {row['role_correct']}/{row['conversations']} ({row['role_accuracy']:.1%}) "
            f"| {row['der']:.2%} | {row['miss']:.2%} | {row['false_alarm']:.2%} | {row['confusion']:.2%} "
            f"| {row['wer']:.2%} | {gains} |"
        )
    write_results(args.out, summary)


if __name__ == "__main__":
    main()
