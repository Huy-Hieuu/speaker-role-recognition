"""Two-speaker diarization from WavLM speaker embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src.audio import SAMPLE_RATE

EMBEDDING_MODEL = "microsoft/wavlm-base-plus-sv"
MIN_EMBED_SECONDS = 0.6
MIN_CLUSTER_SECONDS = 1.5
# Cosine similarity at or above which the two cluster centroids are treated as one voice.
# 0.86 is the same-speaker threshold suggested on the wavlm-base-plus-sv model card.
SAME_SPEAKER_SIMILARITY = 0.86
SPEAKER_LABELS = ("A", "B")


class SpeakerEmbedder:
    def __init__(self, device: str = "cpu", model_name: str = EMBEDDING_MODEL):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device
        self._features = AutoFeatureExtractor.from_pretrained(model_name)
        self._model = WavLMForXVector.from_pretrained(model_name).to(device).eval()

    def embed(self, samples: np.ndarray) -> np.ndarray:
        """L2-normalized x-vector; clips shorter than 0.6 s are tiled to 0.6 s first."""
        import torch

        needed = int(MIN_EMBED_SECONDS * SAMPLE_RATE)
        if len(samples) == 0:
            raise ValueError("cannot embed an empty segment")
        if len(samples) < needed:
            samples = np.tile(samples, math.ceil(needed / len(samples)))[:needed]
        inputs = self._features(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            vector = self._model(**inputs.to(self.device)).embeddings[0]
        return torch.nn.functional.normalize(vector, dim=-1).cpu().numpy()


@dataclass
class Diarization:
    labels: list[str]
    num_speakers: int
    method: str
    centroid_similarity: float | None = None
    warnings: list[str] = field(default_factory=list)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def cluster_two_speakers(
    embeddings: np.ndarray,
    durations: list[float],
    min_cluster_seconds: float = MIN_CLUSTER_SECONDS,
    same_speaker_similarity: float = SAME_SPEAKER_SIMILARITY,
) -> Diarization:
    """Label time-ordered segments A/B, with A the speaker of the first segment.

    Ward clustering runs only on segments of at least `min_cluster_seconds`; the
    others join the nearest centroid by cosine similarity. With fewer than two
    long segments all segments are clustered (flagged as less reliable). If the
    two centroids are as similar as one voice, one speaker is reported instead of
    inventing a second.
    """
    count = len(durations)
    if count == 0:
        return Diarization([], 0, "none", warnings=["No speech detected."])
    if count == 1:
        return Diarization(
            ["A"], 1, "single_segment", warnings=["Only one speech segment; two speakers cannot be separated."]
        )
    from sklearn.cluster import AgglomerativeClustering

    vectors = _normalize(np.asarray(embeddings, dtype=np.float64))
    long_ids = [i for i, d in enumerate(durations) if d >= min_cluster_seconds]
    warnings: list[str] = []
    if len(long_ids) >= 2:
        fit_ids, method = long_ids, "ward_long_segments"
    else:
        fit_ids, method = list(range(count)), "ward_all_segments"
        warnings.append(
            f"Fewer than two segments of at least {min_cluster_seconds:g} s; clustered all segments "
            "(short segments make speaker separation less reliable)."
        )
    fitted = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(vectors[fit_ids])
    centroids = _normalize(np.stack([vectors[fit_ids][fitted == k].mean(axis=0) for k in (0, 1)]))
    similarity = float(centroids[0] @ centroids[1])
    if similarity >= same_speaker_similarity:
        warnings.append(
            f"The two voice clusters are too similar (cosine {similarity:.3f} >= {same_speaker_similarity:g}); "
            "reporting one speaker instead of inventing a second."
        )
        return Diarization(["A"] * count, 1, method, similarity, warnings)

    clusters = np.argmax(vectors @ centroids.T, axis=1)
    clusters[fit_ids] = fitted
    first = clusters[0]
    labels = [SPEAKER_LABELS[0] if c == first else SPEAKER_LABELS[1] for c in clusters]
    return Diarization(labels, 2, method, similarity, warnings)
