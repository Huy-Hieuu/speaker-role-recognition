"""Standard metrics for each pipeline component (pure numpy; no models).

Segments are dicts with `start` and `end` in seconds and, for speaker metrics, a
`speaker` label: the labels.json format of src/evaluation.py and the pipeline's
output rows. Time is scored on a frame grid (default 10 ms) without a forgiveness
collar; overlapping speech is allowed in both reference and hypothesis.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.dialogue import words

FRAME_SECONDS = 0.01


def _frame(seconds: float, step: float) -> int:
    return round(seconds / step)


def speech_mask(segments: list[dict], frames: int, step: float = FRAME_SECONDS) -> np.ndarray:
    """Boolean frame mask that is True where any segment is active."""
    mask = np.zeros(frames, dtype=bool)
    for segment in segments:
        mask[_frame(segment["start"], step) : _frame(segment["end"], step)] = True
    return mask


def _speaker_masks(segments: list[dict], frames: int, step: float) -> tuple[list[str], np.ndarray]:
    names = sorted({segment["speaker"] for segment in segments})
    masks = (
        np.stack([speech_mask([s for s in segments if s["speaker"] == name], frames, step) for name in names])
        if names
        else np.zeros((0, frames), dtype=bool)
    )
    return names, masks


def _end_frame(*segment_lists: list[dict], step: float) -> int:
    return max((_frame(s["end"], step) for segments in segment_lists for s in segments), default=0)


def vad_frame_counts(
    reference: list[dict], hypothesis: list[dict], duration: float, step: float = FRAME_SECONDS
) -> dict:
    """Speech/non-speech frame confusion counts; pass several files' sums to `detection_rates`."""
    frames = max(_frame(duration, step), _end_frame(reference, hypothesis, step=step))
    ref = speech_mask(reference, frames, step)
    hyp = speech_mask(hypothesis, frames, step)
    return {
        "true_positive": int(np.sum(ref & hyp)),
        "false_positive": int(np.sum(~ref & hyp)),
        "false_negative": int(np.sum(ref & ~hyp)),
        "true_negative": int(np.sum(~ref & ~hyp)),
    }


def detection_rates(counts: dict) -> dict:
    """Precision, recall, F1, miss rate and false-alarm rate from frame counts.

    miss_rate = missed speech / reference speech; false_alarm_rate = false speech /
    reference non-speech (detection convention, not the DER convention).
    """
    tp, fp, fn, tn = (counts[k] for k in ("true_positive", "false_positive", "false_negative", "true_negative"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "miss_rate": fn / (tp + fn) if tp + fn else 0.0,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def speech_regions(segments: list[dict], step: float = FRAME_SECONDS) -> list[tuple[float, float]]:
    """Merge touching or overlapping segments into (start, end) speech regions."""
    regions: list[list[float]] = []
    for segment in sorted(segments, key=lambda s: s["start"]):
        if regions and segment["start"] <= regions[-1][1] + step / 2:
            regions[-1][1] = max(regions[-1][1], segment["end"])
        else:
            regions.append([segment["start"], segment["end"]])
    return [(start, end) for start, end in regions]


def boundary_errors_ms(reference: list[dict], hypothesis: list[dict]) -> list[float]:
    """For every reference region start (end), the distance in ms to the nearest hypothesis start (end).

    Empty when either side has no speech. A VAD that joins two reference regions has
    no boundary inside the joint, so that reference boundary takes a large error.
    """
    ref, hyp = speech_regions(reference), speech_regions(hypothesis)
    if not ref or not hyp:
        return []
    errors = []
    for side in (0, 1):
        candidates = np.array([region[side] for region in hyp])
        errors += [float(np.min(np.abs(candidates - region[side])) * 1000) for region in ref]
    return errors


def _overlap(reference: list[dict], hypothesis: list[dict], step: float):
    frames = _end_frame(reference, hypothesis, step=step)
    ref_names, ref = _speaker_masks(reference, frames, step)
    hyp_names, hyp = _speaker_masks(hypothesis, frames, step)
    overlap = ref.astype(np.int64) @ hyp.T.astype(np.int64)
    return ref_names, ref, hyp_names, hyp, overlap


def diarization_error(reference: list[dict], hypothesis: list[dict], step: float = FRAME_SECONDS) -> dict:
    """Diarization error rate and its parts (NIST md-eval definition, no collar).

    Per frame with N_ref reference and N_hyp hypothesis speakers: miss = max(0, N_ref - N_hyp),
    false alarm = max(0, N_hyp - N_ref), confusion = min(N_ref, N_hyp) - correctly mapped speakers.
    Hypothesis labels are mapped one-to-one to reference speakers to maximize overlap
    (Hungarian). Rates are fractions of reference speech; seconds are also returned so
    several files can be pooled.
    """
    ref_names, ref, hyp_names, hyp, overlap = _overlap(reference, hypothesis, step)
    rows, cols = linear_sum_assignment(-overlap) if overlap.size else ([], [])
    mapping = {hyp_names[c]: ref_names[r] for r, c in zip(rows, cols, strict=True)}
    n_ref, n_hyp = ref.sum(axis=0), hyp.sum(axis=0)
    correct = int(sum(overlap[r, c] for r, c in zip(rows, cols, strict=True)))
    total = int(n_ref.sum())
    seconds = {
        "reference_seconds": total * step,
        "miss_seconds": int(np.maximum(n_ref - n_hyp, 0).sum()) * step,
        "false_alarm_seconds": int(np.maximum(n_hyp - n_ref, 0).sum()) * step,
        "confusion_seconds": (int(np.minimum(n_ref, n_hyp).sum()) - correct) * step,
    }
    return {**seconds, **error_rates(seconds), "mapping": mapping}


DER_SECONDS = ("reference_seconds", "miss_seconds", "false_alarm_seconds", "confusion_seconds")


def error_rates(seconds: dict) -> dict:
    """DER parts as fractions of reference speech, from (possibly pooled) second totals."""
    total = seconds["reference_seconds"]
    parts = {
        name: seconds[f"{name}_seconds"] / total if total else 0.0 for name in ("miss", "false_alarm", "confusion")
    }
    return {**parts, "der": sum(parts.values())}


def pooled_diarization_error(results: list[dict]) -> dict:
    """DER over several files: sum the seconds of each part, then divide by total reference speech."""
    seconds = {key: sum(result[key] for result in results) for key in DER_SECONDS}
    return {**seconds, **error_rates(seconds)}


def purity_coverage(reference: list[dict], hypothesis: list[dict], step: float = FRAME_SECONDS) -> dict:
    """Cluster purity and coverage on speech labeled in both reference and hypothesis.

    purity: each hypothesis cluster counts its time with its dominant reference speaker.
    coverage: each reference speaker counts its time in its dominant hypothesis cluster.
    """
    _, _, _, _, overlap = _overlap(reference, hypothesis, step)
    total = overlap.sum()
    if not total:
        return {"purity": None, "coverage": None}
    return {"purity": float(overlap.max(axis=0).sum() / total), "coverage": float(overlap.max(axis=1).sum() / total)}


def verification_scores(scores: np.ndarray, targets: np.ndarray, p_target: float = 0.01) -> dict:
    """Equal error rate and normalized minimum detection cost (C_miss = C_fa = 1).

    `scores` are similarities (higher = more likely the same speaker); `targets` are
    True for same-speaker trials. EER is taken at the threshold where the miss and
    false-alarm rates are closest (their mean is reported).
    """
    scores, targets = np.asarray(scores, dtype=np.float64), np.asarray(targets, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_targets = scores[order], targets[order]
    # a threshold just below each distinct score accepts that score and every higher one
    last = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    accepted_targets = np.r_[0, np.cumsum(sorted_targets)[last]]
    accepted_nontargets = np.r_[0, np.cumsum(~sorted_targets)[last]]
    thresholds = np.r_[np.inf, sorted_scores[last]]
    miss = 1 - accepted_targets / targets.sum()
    false_alarm = accepted_nontargets / (~targets).sum()
    index = int(np.argmin(np.abs(miss - false_alarm)))
    dcf = (p_target * miss + (1 - p_target) * false_alarm) / min(p_target, 1 - p_target)
    return {
        "eer": float((miss[index] + false_alarm[index]) / 2),
        "eer_threshold": float(thresholds[index]),
        "min_dcf": float(dcf.min()),
        "min_dcf_threshold": float(thresholds[int(np.argmin(dcf))]),
        "p_target": p_target,
    }


def rates_at_threshold(scores: np.ndarray, targets: np.ndarray, threshold: float) -> dict:
    """Miss and false-alarm rates when `score >= threshold` means same speaker."""
    scores, targets = np.asarray(scores), np.asarray(targets, dtype=bool)
    accept = scores >= threshold
    return {
        "threshold": threshold,
        "miss_rate": float(np.mean(~accept[targets])),
        "false_alarm_rate": float(np.mean(accept[~targets])),
    }


def edit_distance(reference: list, hypothesis: list) -> int:
    """Levenshtein distance (substitutions + deletions + insertions)."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_item != hyp_item)))
        previous = current
    return previous[-1]


def normalize_text(text: str) -> str:
    """Lowercase words without punctuation, joined by single spaces (same tokens as the role features)."""
    return " ".join(words(text))


def text_errors(references: list[str], hypotheses: list[str]) -> dict:
    """Corpus WER and CER after `normalize_text`: total edits / total reference units.

    CER counts characters of the normalized text, spaces included.
    """
    totals = {"word_errors": 0, "words": 0, "char_errors": 0, "chars": 0}
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        ref, hyp = normalize_text(reference), normalize_text(hypothesis)
        totals["word_errors"] += edit_distance(ref.split(), hyp.split())
        totals["words"] += len(ref.split())
        totals["char_errors"] += edit_distance(list(ref), list(hyp))
        totals["chars"] += len(ref)
    return {
        **totals,
        "wer": totals["word_errors"] / totals["words"] if totals["words"] else None,
        "cer": totals["char_errors"] / totals["chars"] if totals["chars"] else None,
    }
