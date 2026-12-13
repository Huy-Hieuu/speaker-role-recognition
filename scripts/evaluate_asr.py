"""PhoWhisper alone: WER/CER on reference segments, compared with WER on VAD segments.

    python -m scripts.evaluate_asr [data/demo_audio | my_labels.json ...] [--vad silero] [--vivos-utterances 200]

Labeled audio (needs `text` per segment):
  oracle segments  each reference segment is cut from the mono audio and transcribed;
                   WER per segment, pooled over all segments.
  VAD segments     the normal pipeline (VAD -> clustering -> ASR). Its segments do not
                   line up with the reference, so this is scored per conversation: all
                   hypothesis text in time order vs all reference text in time order.
                   The oracle transcripts are scored the same way for a fair comparison.
VIVOS (real read speech, optional): --vivos-utterances evenly spaced test utterances.
Text is lowercased and punctuation is removed before scoring (src.metrics.normalize_text).
Writes outputs/eval/asr/results.json.
"""

from __future__ import annotations

import argparse

from src.asr import ASR_MODEL
from src.audio import load_channels
from src.device import DEVICE_CHOICES
from src.evaluation import load_labels, reference_oracle, require_label_files, write_results
from src.metrics import text_errors
from src.pipeline import Models, PipelineOptions, analyze_audio
from src.segmentation import VAD_METHODS
from src.vivos import load_vivos_test


def joined(rows: list[dict]) -> str:
    return " ".join(row.get("text") or "" for row in sorted(rows, key=lambda r: r["start"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["data/demo_audio"])
    parser.add_argument("--vad", choices=VAD_METHODS, default="silero")
    parser.add_argument("--vivos-utterances", type=int, default=200, help="0 skips VIVOS")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--out", default="outputs/eval/asr/results.json")
    args = parser.parse_args()

    models = Models(args.device)
    segment_refs, segment_hyps, conversation_refs, oracle_hyps, vad_hyps, per_file = [], [], [], [], [], []
    for path in require_label_files(args.paths):
        labels = load_labels(path)
        channels = load_channels(labels["audio_path"])
        oracle = analyze_audio(channels, models, oracle=reference_oracle(labels, ("vad", "speakers")))
        system = analyze_audio(channels, models, PipelineOptions(vad=args.vad))
        references = [s.get("text", "") for s in sorted(labels["segments"], key=lambda s: s["start"])]
        segment_refs += references
        segment_hyps += [row["text"] for row in oracle["segments"]]
        conversation_refs.append(joined(labels["segments"]))
        oracle_hyps.append(joined(oracle["segments"]))
        vad_hyps.append(joined(system["segments"]))
        per_file.append(
            {
                "labels": str(path),
                "oracle_segments": text_errors([conversation_refs[-1]], [oracle_hyps[-1]]),
                "vad_segments": text_errors([conversation_refs[-1]], [vad_hyps[-1]]),
                "examples": [
                    {"reference": r, "hypothesis": row["text"]}
                    for r, row in list(zip(references, oracle["segments"], strict=True))[:3]
                ],
            }
        )
    results = {
        "oracle_segments_per_segment": text_errors(segment_refs, segment_hyps),
        "oracle_segments_per_conversation": text_errors(conversation_refs, oracle_hyps),
        f"{args.vad}_vad_segments_per_conversation": text_errors(conversation_refs, vad_hyps),
    }
    if args.vivos_utterances:
        utterances = load_vivos_test()
        chosen = utterances[:: max(len(utterances) // args.vivos_utterances, 1)][: args.vivos_utterances]
        results["vivos_utterances"] = text_errors(
            [u["text"] for u in chosen], [models.transcriber.transcribe(u["samples"]) for u in chosen]
        )

    summary = {
        "model": ASR_MODEL,
        "device": models.device,
        "files": len(per_file),
        "results": results,
        "per_file": per_file,
    }
    print(f"{len(per_file)} labeled file(s), {ASR_MODEL}, device={models.device}")
    print("| input | reference words | WER | CER |\n|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r['words']} | {r['wer']:.2%} | {r['cer']:.2%} |")
    write_results(args.out, summary)


if __name__ == "__main__":
    main()
