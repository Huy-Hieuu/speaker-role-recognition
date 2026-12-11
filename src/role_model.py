"""PhoBERT + logistic regression role classifier (call-center agent vs customer).

Each speaker's turns are joined into one document. The document is word-segmented
with underthesea and encoded by frozen PhoBERT-base-v2. PhoBERT accepts at most
256 positions, so the token sequence is split into consecutive chunks of 254
tokens (plus <s> and </s>); the document embedding is the token-weighted mean of
every chunk's last hidden states, so long speakers are not truncated. Four
handcrafted features are appended, then StandardScaler + LogisticRegression.
Training and inference both go through `speaker_documents` and `feature_rows`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.dialogue import SpeakerDocument, words
from src.role_rules import POLITE_PARTICLES

PHOBERT_MODEL = "vinai/phobert-base-v2"
CHUNK_TOKENS = 254
FEATURE_SETS = ("all", "embedding", "handcrafted")
HANDCRAFTED_NAMES = ("particle_density", "question_density", "avg_turn_words", "spoke_first")
DEFAULT_MODEL_PATH = Path("models/role_model.joblib")


def handcrafted_features(document: SpeakerDocument) -> np.ndarray:
    tokens = words(document.text)
    turns = max(len(document.turns), 1)
    return np.array(
        [
            sum(token in POLITE_PARTICLES for token in tokens) / max(len(tokens), 1),
            sum(turn.count("?") for turn in document.turns) / turns,
            len(tokens) / turns,
            float(document.spoke_first),
        ]
    )


class PhoBertEncoder:
    def __init__(self, device: str = "cpu", model_name: str = PHOBERT_MODEL):
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(device).eval()

    @property
    def dimension(self) -> int:
        return self._model.config.hidden_size

    def encode(self, text: str) -> np.ndarray:
        import torch
        from underthesea import word_tokenize

        segmented = word_tokenize(text, format="text") if text.strip() else ""
        ids = self._tokenizer(segmented, add_special_tokens=False, verbose=False)["input_ids"]
        if not ids:
            return np.zeros(self.dimension, dtype=np.float32)
        chunks = [ids[i : i + CHUNK_TOKENS] for i in range(0, len(ids), CHUNK_TOKENS)]
        tok = self._tokenizer
        rows = [[tok.cls_token_id, *chunk, tok.sep_token_id] for chunk in chunks]
        width = max(map(len, rows))
        input_ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            input_ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = 1
        with torch.inference_mode():
            hidden = self._model(
                input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device)
            ).last_hidden_state
        weights = mask.to(hidden.device).unsqueeze(-1).to(hidden.dtype)
        return ((hidden * weights).sum(dim=(0, 1)) / weights.sum()).float().cpu().numpy()


def feature_rows(embeddings: np.ndarray, handcrafted: np.ndarray, feature_set: str = "all") -> np.ndarray:
    """Columns fed to the scaler: PhoBERT embedding, handcrafted features, or both."""
    if feature_set == "all":
        return np.hstack([embeddings, handcrafted])
    if feature_set == "embedding":
        return embeddings
    if feature_set == "handcrafted":
        return handcrafted
    raise ValueError(f"unknown feature set {feature_set!r}; choose from {FEATURE_SETS}")


def encode_documents(documents: list[SpeakerDocument], encoder: PhoBertEncoder | None) -> tuple[np.ndarray, np.ndarray]:
    """(PhoBERT embeddings, handcrafted features); embeddings are empty when no encoder."""
    handcrafted = np.stack([handcrafted_features(d) for d in documents])
    if encoder is None:
        return np.zeros((len(documents), 0)), handcrafted
    return np.stack([encoder.encode(d.text) for d in documents]), handcrafted


@dataclass
class RoleClassifier:
    pipeline: object  # sklearn Pipeline(StandardScaler, LogisticRegression)
    feature_set: str = "all"
    encoder_name: str = PHOBERT_MODEL

    @property
    def needs_encoder(self) -> bool:
        return self.feature_set != "handcrafted"

    def agent_probabilities(self, documents: list[SpeakerDocument], encoder: PhoBertEncoder | None) -> np.ndarray:
        embeddings, handcrafted = encode_documents(documents, encoder if self.needs_encoder else None)
        return self.predict_rows(feature_rows(embeddings, handcrafted, self.feature_set))

    def predict_rows(self, rows: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(rows)[:, 1]

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "feature_set": self.feature_set, "encoder_name": self.encoder_name},
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> RoleClassifier:
        import joblib

        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found; train it with: python -m src.train_role_model")
        return cls(**joblib.load(path))


def fit_role_classifier(
    rows: np.ndarray, is_agent: np.ndarray, feature_set: str = "all", encoder_name: str = PHOBERT_MODEL
) -> RoleClassifier:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=0))
    pipeline.fit(rows, is_agent)
    return RoleClassifier(pipeline, feature_set, encoder_name)


@dataclass(frozen=True)
class RoleDecision:
    scores: dict[str, float]
    roles: dict[str, str]
    margin: float


def decide_call_center_roles(scores: dict[str, float]) -> RoleDecision | None:
    """Higher agent score -> agent, the other speaker -> customer. Needs exactly two speakers."""
    if len(scores) != 2:
        return None
    agent = max(scores, key=scores.__getitem__)
    first, second = scores.values()
    return RoleDecision(
        scores=dict(scores),
        roles={speaker: "agent" if speaker == agent else "customer" for speaker in scores},
        margin=abs(first - second),
    )
