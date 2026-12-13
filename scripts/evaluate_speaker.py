"""WavLM x-vectors alone: speaker verification on VIVOS test (real Vietnamese speech).

    python -m scripts.evaluate_speaker [--device auto] [--p-target 0.01]

Input is pre-cut voice segments: every VIVOS test utterance is embedded once by the
pipeline's SpeakerEmbedder, and every pair of utterances is one trial (target =
same speaker, non-target = different speakers). The score is the cosine of the two
L2-normalized x-vectors. Reports EER, normalized minDCF (C_miss = C_fa = 1), the
miss and false-alarm rates at the pipeline's same-voice threshold, and the cosine
distribution of target vs non-target pairs. VIVOS is CC BY-NC-SA 4.0 (learning use
only); the first run downloads its 85 MB test split into the Hugging Face cache.
Embeddings are cached in outputs/eval/speaker/vivos_embeddings.npz.
Writes outputs/eval/speaker/results.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.device import DEVICE_CHOICES
from src.diarize import EMBEDDING_MODEL, SAME_SPEAKER_SIMILARITY
from src.evaluation import write_results
from src.metrics import rates_at_threshold, verification_scores
from src.pipeline import Models
from src.vivos import VIVOS_REPO, vivos_embeddings

EMBEDDING_CACHE = Path("outputs/eval/speaker/vivos_embeddings.npz")
HISTOGRAM_EDGES = np.round(np.arange(-0.2, 1.0001, 0.05), 2)


def distribution(scores: np.ndarray) -> dict:
    return {
        "trials": len(scores),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        **{f"p{q}": float(np.percentile(scores, q)) for q in (1, 5, 50, 95, 99)},
        "histogram_counts": np.histogram(np.clip(scores, -0.2, 1.0), HISTOGRAM_EDGES)[0].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--p-target", type=float, default=0.01, help="prior of a target trial for minDCF")
    parser.add_argument("--out", default="outputs/eval/speaker/results.json")
    args = parser.parse_args()

    models = Models(args.device)
    data = vivos_embeddings(models.embedder, EMBEDDING_CACHE)
    embeddings, speakers = data["embeddings"], np.array(data["speaker"])
    upper = np.triu_indices(len(speakers), k=1)
    scores = (embeddings @ embeddings.T)[upper]
    targets = speakers[upper[0]] == speakers[upper[1]]

    summary = {
        "dataset": f"{VIVOS_REPO} test split (CC BY-NC-SA 4.0)",
        "model": EMBEDDING_MODEL,
        "device": models.device,
        "utterances": len(speakers),
        "speakers": len(set(speakers)),
        "mean_utterance_seconds": float(np.mean(data["seconds"])),
        "target_trials": int(targets.sum()),
        "nontarget_trials": int((~targets).sum()),
        **verification_scores(scores, targets, args.p_target),
        "at_pipeline_threshold": rates_at_threshold(scores, targets, SAME_SPEAKER_SIMILARITY),
        "histogram_edges": HISTOGRAM_EDGES.tolist(),
        "cosine_same_speaker": distribution(scores[targets]),
        "cosine_different_speaker": distribution(scores[~targets]),
    }

    s = summary
    print(
        f"{s['utterances']} VIVOS test utterances, {s['speakers']} speakers, "
        f"{s['target_trials']} same-speaker + {s['nontarget_trials']} different-speaker trials, device={s['device']}"
    )
    print(
        f"| EER | EER threshold | minDCF (p_target={args.p_target:g}) | cos {SAME_SPEAKER_SIMILARITY:.2f}: miss / FA |"
    )
    print("|---|---|---|---|")
    at = s["at_pipeline_threshold"]
    print(
        f"| {s['eer']:.2%} | {s['eer_threshold']:.3f} | {s['min_dcf']:.3f} "
        f"| {at['miss_rate']:.1%} / {at['false_alarm_rate']:.1%} |"
    )
    print("| cosine | mean | std | p5 | p50 | p95 |\n|---|---|---|---|---|---|")
    for name in ("cosine_same_speaker", "cosine_different_speaker"):
        d = s[name]
        print(
            f"| {name.removeprefix('cosine_')} | {d['mean']:.3f} | {d['std']:.3f} "
            f"| {d['p5']:.3f} | {d['p50']:.3f} | {d['p95']:.3f} |"
        )
    write_results(args.out, summary)


if __name__ == "__main__":
    main()
