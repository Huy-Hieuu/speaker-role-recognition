"""VIVOS test split: real Vietnamese read speech with speaker ids (speaker and clustering evals).

VIVOS (AILAB, VNU-HCM) is licensed CC BY-NC-SA 4.0: research and learning use only.
Only this loader is part of the repository; the audio stays in the Hugging Face cache
($HF_HOME/hub, one 85 MB parquet file) and is never committed.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from src.audio import SAMPLE_RATE, resample

VIVOS_REPO = "AILAB-VNUHCM/vivos"
VIVOS_TEST_FILE = "default/test/0000.parquet"


def load_vivos_test() -> list[dict]:
    """Utterances as dicts: id, speaker, text, samples (float32, 16 kHz), seconds."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(VIVOS_REPO, VIVOS_TEST_FILE, repo_type="dataset", revision="refs/convert/parquet")
    utterances = []
    for row in pq.read_table(path).to_pylist():
        samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        samples = resample(samples, rate)
        utterances.append(
            {
                "id": Path(row["path"]).stem,
                "speaker": row["speaker_id"],
                "text": row["sentence"],
                "samples": samples,
                "seconds": len(samples) / SAMPLE_RATE,
            }
        )
    return sorted(utterances, key=lambda u: u["id"])


def vivos_embeddings(embedder, cache: Path) -> dict:
    """WavLM x-vectors of every VIVOS test utterance, cached in `cache` (.npz + .json).

    Returns ids, speakers, seconds (lists) and embeddings (utterances x dimension).
    """
    meta_path = cache.with_suffix(".json")
    if cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {**meta, "embeddings": np.load(cache)["embeddings"]}
    utterances = load_vivos_test()
    embeddings = []
    for index, utterance in enumerate(utterances):
        embeddings.append(embedder.embed(utterance["samples"]))
        if (index + 1) % 100 == 0:
            print(f"embedded {index + 1}/{len(utterances)} VIVOS utterances")
    meta = {key: [u[key] for u in utterances] for key in ("id", "speaker", "seconds")}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, embeddings=np.stack(embeddings))
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return {**meta, "embeddings": np.stack(embeddings)}
