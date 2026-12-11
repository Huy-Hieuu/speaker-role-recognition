"""Train the PhoBERT + logistic regression role classifier.

    python -m src.train_role_model [--device auto] [--text-model vinai/phobert-base-v2] [--out models/role_model.joblib]

Trains on data/synthetic/train.jsonl (two aggregated rows per conversation:
agent text and customer text) and reports validation accuracy of picking the
agent within each val conversation.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from src.data import load_split, role_documents, training_rows
from src.device import DEVICE_CHOICES, resolve_device
from src.role_model import (
    DEFAULT_MODEL_PATH,
    FEATURE_SETS,
    PHOBERT_MODEL,
    PhoBertEncoder,
    decide_call_center_roles,
    encode_documents,
    feature_rows,
    fit_role_classifier,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--features", choices=FEATURE_SETS, default="all")
    parser.add_argument(
        "--text-model",
        default=PHOBERT_MODEL,
        help="Hugging Face PhoBERT checkpoint; stored in the saved model and reused at inference",
    )
    parser.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    started = time.perf_counter()
    device = resolve_device(args.device)
    train = load_split("train")
    documents, labels = training_rows(train)
    encoder = PhoBertEncoder(device, args.text_model) if args.features != "handcrafted" else None
    print(
        f"device={device} train_conversations={len(train)} rows={len(documents)} features={args.features} "
        f"text_model={args.text_model}"
    )
    embeddings, handcrafted = encode_documents(documents, encoder)
    rows = feature_rows(embeddings, handcrafted, args.features)
    classifier = fit_role_classifier(rows, labels, args.features, args.text_model)

    val = load_split("val")
    correct, margins = 0, []
    for conversation in val:
        roles = role_documents(conversation)
        scores = classifier.agent_probabilities(list(roles.values()), encoder)
        decision = decide_call_center_roles(dict(zip(roles, map(float, scores), strict=True)))
        correct += decision.roles["agent"] == "agent"
        margins.append(decision.margin)
    classifier.save(args.out)
    print(
        f"val agent-pick accuracy: {correct}/{len(val)} ({correct / len(val):.1%}), mean margin {np.mean(margins):.3f}"
    )
    print(f"saved {args.out} in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
