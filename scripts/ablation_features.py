"""Feature ablation for the logistic-regression head: embedding only, handcrafted only, both.

    python -m scripts.ablation_features [data/demo_audio ...] [--vad silero] [--device auto] [--text-model NAME]

Each head is trained on data/synthetic/train.jsonl with the same feature code as
src.train_role_model, then scored on clean and ASR text of the labeled stereo
conversations (ASR transcripts shared with scripts.evaluate_asr_robustness).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.evaluate import format_cell
from scripts.evaluate_asr_robustness import ASR_CACHE, labeled_stereo_files
from src.data import load_split, training_rows
from src.device import DEVICE_CHOICES
from src.evaluation import (
    CachedEncoder,
    agent_pick_accuracy,
    load_asr_documents,
    load_labels,
    model_scorer,
    reference_documents,
)
from src.pipeline import Models
from src.role_model import FEATURE_SETS, PHOBERT_MODEL, encode_documents, feature_rows, fit_role_classifier
from src.segmentation import VAD_METHODS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["data/demo_audio"])
    parser.add_argument("--vad", choices=VAD_METHODS, default="silero")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--text-model", default=PHOBERT_MODEL, help="PhoBERT checkpoint used for every variant")
    parser.add_argument("--out", default="outputs/ablation_features.json")
    args = parser.parse_args()

    files = labeled_stereo_files(args.paths)
    models = Models(args.device)
    encoder = CachedEncoder(models.text_encoder(args.text_model))
    documents, labels = training_rows(load_split("train"))
    embeddings, handcrafted = encode_documents(documents, encoder)
    clean = [reference_documents(load_labels(p)) for p in files]
    asr = list(load_asr_documents(files, models, args.vad, ASR_CACHE).values())

    results = {}
    for feature_set in FEATURE_SETS:
        rows = feature_rows(embeddings, handcrafted, feature_set)
        classifier = fit_role_classifier(rows, labels, feature_set, args.text_model)
        scorer = model_scorer(classifier, encoder)
        results[feature_set] = {"clean": agent_pick_accuracy(clean, scorer), "asr": agent_pick_accuracy(asr, scorer)}

    summary = {"conversations": len(files), "train_rows": len(documents), "vad": args.vad, "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{len(files)} labeled stereo conversations, {len(documents)} training rows, VAD={args.vad}")
    print("| features | clean text | ASR text |\n|---|---|---|")
    for feature_set, result in results.items():
        print(f"| {feature_set} | {format_cell(result['clean'])} | {format_cell(result['asr'])} |")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
