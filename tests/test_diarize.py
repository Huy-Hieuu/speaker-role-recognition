import numpy as np
import pytest

from src.diarize import cluster_two_speakers

RNG = np.random.default_rng(0)
VOICE_X = np.eye(16)[0]
VOICE_Y = np.eye(16)[1]


def noisy(voice, count):
    return [voice + 0.05 * RNG.standard_normal(16) for _ in range(count)]


def test_no_segments_reports_no_speakers():
    result = cluster_two_speakers(np.zeros((0, 16)), [])
    assert (result.labels, result.num_speakers) == ([], 0)


def test_one_segment_is_one_speaker_not_two():
    result = cluster_two_speakers(np.array(noisy(VOICE_X, 1)), [3.0])
    assert (result.labels, result.num_speakers) == (["A"], 1)
    assert result.warnings


def test_first_speaker_is_a_and_short_segments_follow_centroids():
    # time order: Y long, X long, Y short, X long, Y long, X short
    vectors = np.array(
        [
            *noisy(VOICE_Y, 1),
            *noisy(VOICE_X, 1),
            *noisy(VOICE_Y, 1),
            *noisy(VOICE_X, 1),
            *noisy(VOICE_Y, 1),
            *noisy(VOICE_X, 1),
        ]
    )
    durations = [2.0, 2.5, 0.4, 1.8, 3.0, 0.7]
    result = cluster_two_speakers(vectors, durations)
    assert result.method == "ward_long_segments"
    assert result.labels == ["A", "B", "A", "B", "A", "B"]
    assert result.num_speakers == 2


def test_too_few_long_segments_clusters_everything_with_warning():
    vectors = np.array([*noisy(VOICE_X, 2), *noisy(VOICE_Y, 2)])
    result = cluster_two_speakers(vectors, [0.8, 1.0, 0.9, 1.2])
    assert result.method == "ward_all_segments"
    assert result.labels == ["A", "A", "B", "B"]
    assert any("Fewer than two" in w for w in result.warnings)


def test_single_voice_is_not_split_into_two_speakers():
    vectors = np.array(noisy(VOICE_X, 6))
    result = cluster_two_speakers(vectors, [2.0] * 6)
    assert result.num_speakers == 1
    assert set(result.labels) == {"A"}
    assert result.centroid_similarity == pytest.approx(1.0, abs=0.05)
