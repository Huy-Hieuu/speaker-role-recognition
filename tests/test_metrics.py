"""Per-component metrics on small cases whose answers can be checked by hand."""

import pytest

from src.metrics import (
    boundary_errors_ms,
    detection_rates,
    diarization_error,
    pooled_diarization_error,
    purity_coverage,
    text_errors,
    vad_frame_counts,
    verification_scores,
)


def seg(start, end, speaker="s"):
    return {"start": start, "end": end, "speaker": speaker}


def test_vad_frame_scores_half_overlap():
    # 5 s file, reference speech 1-3 s, detected 2-4 s: 1 s hit, 1 s missed, 1 s false, 2 s silence
    rates = detection_rates(vad_frame_counts([seg(1, 3)], [seg(2, 4)], duration=5.0))
    assert rates["precision"] == pytest.approx(0.5)
    assert rates["recall"] == pytest.approx(0.5)
    assert rates["f1"] == pytest.approx(0.5)
    assert rates["miss_rate"] == pytest.approx(0.5)
    assert rates["false_alarm_rate"] == pytest.approx(1 / 3)


def test_vad_detects_nothing():
    rates = detection_rates(vad_frame_counts([seg(1, 3)], [], duration=5.0))
    assert (rates["f1"], rates["miss_rate"], rates["false_alarm_rate"]) == (0.0, 1.0, 0.0)


def test_boundary_error_per_start_and_end():
    errors = boundary_errors_ms([seg(1.0, 3.0)], [seg(1.1, 2.8)])
    assert errors == pytest.approx([100.0, 200.0])


def test_joined_turns_cost_the_inner_boundaries():
    # two reference turns 0-2 and 2.4-4; the VAD joins them into one region 0-4
    errors = boundary_errors_ms([seg(0, 2, "a"), seg(2.4, 4, "b")], [seg(0, 4)])
    assert sorted(errors) == pytest.approx([0.0, 0.0, 2000.0, 2400.0])


def test_der_splits_into_confusion_and_miss():
    # reference A 0-4, B 4-8; hypothesis X 0-5, Y 5-7: B 4-5 is confused, 7-8 is missed
    result = diarization_error([seg(0, 4, "A"), seg(4, 8, "B")], [seg(0, 5, "X"), seg(5, 7, "Y")])
    assert result["mapping"] == {"X": "A", "Y": "B"}
    assert result["confusion"] == pytest.approx(1 / 8)
    assert result["miss"] == pytest.approx(1 / 8)
    assert result["false_alarm"] == pytest.approx(0.0)
    assert result["der"] == pytest.approx(0.25)


def test_der_false_alarm_and_pooling():
    first = diarization_error([seg(0, 4, "A"), seg(4, 8, "B")], [seg(0, 5, "X"), seg(5, 9, "Y")])
    assert (first["false_alarm"], first["confusion"], first["miss"]) == pytest.approx((1 / 8, 1 / 8, 0.0))
    perfect = diarization_error([seg(0, 8, "A")], [seg(0, 8, "Z")])
    assert perfect["der"] == 0.0
    # pooled: 2 s of errors over 16 s of reference speech
    assert pooled_diarization_error([first, perfect])["der"] == pytest.approx(2 / 16)


def test_one_cluster_for_two_speakers_is_confusion():
    result = diarization_error([seg(0, 3, "A"), seg(3, 4, "B")], [seg(0, 4, "X")])
    assert result["confusion"] == pytest.approx(1 / 4)


def test_purity_and_coverage_differ_when_a_speaker_is_split():
    # reference A 0-4, B 4-8; hypothesis splits B into Y 4-6 and Z 6-8
    result = purity_coverage([seg(0, 4, "A"), seg(4, 8, "B")], [seg(0, 4, "X"), seg(4, 6, "Y"), seg(6, 8, "Z")])
    assert result["purity"] == pytest.approx(1.0)
    assert result["coverage"] == pytest.approx(0.75)


def test_eer_and_min_dcf():
    # targets 0.9 0.8 0.3, non-targets 0.7 0.2 0.1: accepting >= 0.7 gives miss 1/3, false alarm 1/3
    scores = [0.9, 0.8, 0.3, 0.7, 0.2, 0.1]
    targets = [True, True, True, False, False, False]
    result = verification_scores(scores, targets, p_target=0.5)
    assert result["eer"] == pytest.approx(1 / 3)
    assert result["eer_threshold"] == pytest.approx(0.7)
    # best cost: miss 1/3 at threshold 0.8 (or false alarm 1/3 at 0.3) -> 0.5 * 1/3 / 0.5
    assert result["min_dcf"] == pytest.approx(1 / 3)


def test_separable_scores_have_zero_eer():
    result = verification_scores([0.9, 0.8, 0.3, 0.2], [True, True, False, False])
    assert result["eer"] == 0.0
    assert result["min_dcf"] == 0.0


def test_wer_and_cer_ignore_case_and_punctuation():
    # "a b c d" vs "a x c": one substitution + one deletion
    result = text_errors(["A b, c d."], ["a x c"])
    assert (result["word_errors"], result["words"], result["wer"]) == (2, 4, 0.5)
    # characters "a b c d" (7) vs "a x c" (5): substitute b->x, delete " d"
    assert (result["char_errors"], result["chars"]) == (3, 7)


def test_wer_is_pooled_over_utterances():
    result = text_errors(["xin chào", "cảm ơn anh"], ["xin chào", "cám ơn"])
    assert result["wer"] == pytest.approx(2 / 5)
