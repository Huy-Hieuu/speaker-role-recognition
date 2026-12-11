"""Rules vs PhoBERT + LR on clean (reference) text.

    python -m scripts.evaluate [--device auto] [--model models/role_model.joblib]

For each conversation the two role documents are scored; a conversation is
correct when the agent document gets the higher agent score. Writes
outputs/eval_clean.json and prints a table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import load_split, role_documents
from src.device import DEVICE_CHOICES, resolve_device
from src.evaluation import agent_pick_accuracy, model_scorer, rule_scorer
from src.role_model import DEFAULT_MODEL_PATH, PhoBertEncoder, RoleClassifier

SPLITS = ("test", "eval_handwritten")


def format_cell(result: dict) -> str:
    skipped = f", {result['skipped']} skipped" if result["skipped"] else ""
    if not result["conversations"]:
        return f"n/a (0 scored{skipped})"
    return (
        f"{result['correct']}/{result['conversations']} ({result['accuracy']:.1%}), "
        f"mean margin {result['mean_margin']:.3f}, min {result['min_margin']:.3f}{skipped}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--out", default="outputs/eval_clean.json")
    args = parser.parse_args()

    classifier = RoleClassifier.load(args.model)
    encoder = PhoBertEncoder(resolve_device(args.device), classifier.encoder_name) if classifier.needs_encoder else None
    scorers = {"rules": rule_scorer, "phobert_lr": model_scorer(classifier, encoder)}
    results = {}
    for split in SPLITS:
        conversations = [role_documents(c) for c in load_split(split)]
        results[split] = {name: agent_pick_accuracy(conversations, scorer) for name, scorer in scorers.items()}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("| method | " + " | ".join(SPLITS) + " |")
    print("|---|" + "---|" * len(SPLITS))
    for name in scorers:
        print(f"| {name} | " + " | ".join(format_cell(results[s][name]) for s in SPLITS) + " |")
    print("margin = |score(agent) - score(customer)|: rule-score units for rules, probability for PhoBERT + LR")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
