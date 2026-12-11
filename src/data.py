"""Labeled conversation files (JSONL, one conversation per line).

Each line: {"id": str, "scenario": str, "split": str,
            "turns": [{"role": "agent" | "customer", "text": str}, ...]}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.dialogue import SpeakerDocument, speaker_documents

ROLES = ("agent", "customer")
SYNTHETIC_DIR = Path("data/synthetic")
HANDWRITTEN_PATH = Path("data/eval_handwritten.jsonl")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(name: str) -> list[dict]:
    """`train`, `val`, `test` (generated synthetic data) or `eval_handwritten`."""
    path = HANDWRITTEN_PATH if name == "eval_handwritten" else SYNTHETIC_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run: python -m scripts.generate_synthetic_data")
    return read_jsonl(path)


def role_documents(conversation: dict) -> dict[str, SpeakerDocument]:
    """Per-role documents keyed by 'agent' / 'customer'."""
    return speaker_documents((turn["role"], turn["text"]) for turn in conversation["turns"])


def training_rows(conversations: list[dict]) -> tuple[list[SpeakerDocument], np.ndarray]:
    """Two aggregated rows per conversation: (documents, is_agent labels)."""
    documents: list[SpeakerDocument] = []
    labels: list[int] = []
    for conversation in conversations:
        for role, document in role_documents(conversation).items():
            documents.append(document)
            labels.append(int(role == "agent"))
    return documents, np.array(labels)
