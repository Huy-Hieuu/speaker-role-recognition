"""Consumers of analyze_audio output, with lightweight stand-ins for the neural models."""

import numpy as np
import pytest

from src.audio import SAMPLE_RATE
from src.dialogue import words
from src.evaluation import reference_oracle
from src.pipeline import Oracle, PipelineOptions, analyze_audio
from src.role_model import RoleClassifier
from src.segmentation import Segment


class FakeEmbedder:
    """Voice identity = dominant frequency of the segment (stands in for WavLM)."""

    def embed(self, samples):
        spectrum = np.abs(np.fft.rfft(samples, n=SAMPLE_RATE))
        vector = np.zeros(8)
        vector[0 if np.argmax(spectrum) < 300 else 1] = 1.0
        return vector


class FakeTranscriber:
    def transcribe(self, samples):
        spectrum = np.abs(np.fft.rfft(samples, n=SAMPLE_RATE))
        return "Dạ em chào anh ạ, em hỗ trợ gì ạ?" if np.argmax(spectrum) >= 300 else "Tôi muốn hủy gói cước."


class FakeClassifier(RoleClassifier):
    def __init__(self):
        super().__init__(pipeline=None, feature_set="handcrafted")

    def agent_probabilities(self, documents, encoder):
        return np.array([0.9 if "ạ" in words(d.text) else 0.2 for d in documents])


class FakeModels:
    device = "cpu"
    embedder = FakeEmbedder()
    transcriber = FakeTranscriber()
    text_encoder = None

    def role_classifier(self, path):
        return FakeClassifier()


def two_voice_mix(make_tone, make_silence):
    low, high = 200.0, 500.0
    return np.concatenate(
        [
            make_silence(0.3),
            make_tone(2.0, high),
            make_silence(0.5),
            make_tone(2.0, low),
            make_silence(0.5),
            make_tone(0.5, high),
            make_silence(0.5),
            make_tone(1.8, low),
            make_silence(0.3),
        ]
    )


def test_silence_returns_empty_transcript_and_no_roles(make_silence):
    result = analyze_audio(make_silence(3.0)[None], FakeModels(), PipelineOptions(vad="energy", call_center=True))
    assert result["segments"] == []
    assert result["diarization"]["num_speakers"] == 0
    assert result["roles"]["status"] == "unavailable" and result["roles"]["roles"] is None


def test_general_mode_has_neutral_speakers_only(make_tone, make_silence):
    result = analyze_audio(two_voice_mix(make_tone, make_silence)[None], FakeModels(), PipelineOptions(vad="energy"))
    assert [row["speaker"] for row in result["segments"]] == ["A", "B", "A", "B"]
    assert result["roles"] is None
    assert result["speakers"]["A"]["segments"] == 2


def test_call_center_mode_reports_scores_margin_and_one_agent(make_tone, make_silence):
    result = analyze_audio(
        two_voice_mix(make_tone, make_silence)[None], FakeModels(), PipelineOptions(vad="energy", call_center=True)
    )
    roles = result["roles"]
    assert roles["status"] == "ok"
    assert roles["roles"] == {"A": "agent", "B": "customer"}
    assert roles["margin"] == pytest.approx(0.7)
    assert "meaningless for podcasts" in roles["note"]


def test_call_center_mode_refuses_single_speaker(make_tone, make_silence):
    audio = np.concatenate([make_tone(2.0, 500.0), make_silence(0.5), make_tone(2.0, 500.0)])
    result = analyze_audio(audio[None], FakeModels(), PipelineOptions(vad="energy", call_center=True))
    assert result["diarization"]["num_speakers"] == 1
    assert result["roles"]["status"] == "unavailable"


def test_stereo_channels_are_speakers_and_first_talker_is_a(make_tone, make_silence):
    left = np.concatenate([make_silence(2.0), make_tone(1.0, 200.0)])
    right = np.concatenate([make_tone(1.0, 200.0), make_silence(2.0)])
    result = analyze_audio(np.stack([left, right]), FakeModels(), PipelineOptions(vad="energy", stereo_speakers=True))
    assert [(row["channel"], row["speaker"]) for row in result["segments"]] == [(1, "A"), (0, "B")]
    assert result["diarization"]["method"] == "stereo_channels"


def test_stereo_mode_rejects_mono_input(make_tone):
    with pytest.raises(ValueError, match="2-channel"):
        analyze_audio(make_tone(1.0)[None], FakeModels(), PipelineOptions(vad="energy", stereo_speakers=True))


def test_oracle_segments_replace_vad_but_clustering_still_runs(make_tone, make_silence):
    oracle = Oracle(segments=[Segment(0.3, 2.3), Segment(2.8, 4.8)])
    result = analyze_audio(two_voice_mix(make_tone, make_silence)[None], FakeModels(), PipelineOptions(), oracle=oracle)
    assert [(row["start"], row["end"], row["speaker"]) for row in result["segments"]] == [
        (0.3, 2.3, "A"),
        (2.8, 4.8, "B"),
    ]
    assert result["diarization"]["method"] != "oracle"


def test_reference_oracle_feeds_true_speakers_and_text_to_the_role_classifier(make_tone, make_silence):
    labels = {
        "segments": [
            {"start": 2.8, "end": 4.8, "speaker": "customer", "text": "Tôi muốn hủy gói cước."},
            {"start": 0.3, "end": 2.3, "speaker": "agent", "text": "Dạ em chào anh ạ."},
        ]
    }
    result = analyze_audio(
        two_voice_mix(make_tone, make_silence)[None],
        FakeModels(),
        PipelineOptions(call_center=True),
        oracle=reference_oracle(labels, ("vad", "speakers", "asr")),
    )
    assert [(row["speaker"], row["text"]) for row in result["segments"]] == [
        ("agent", "Dạ em chào anh ạ."),
        ("customer", "Tôi muốn hủy gói cước."),
    ]
    assert result["diarization"]["method"] == "oracle"
    assert result["roles"]["roles"] == {"agent": "agent", "customer": "customer"}


def test_oracle_speakers_need_oracle_segments():
    with pytest.raises(ValueError, match="include 'vad'"):
        reference_oracle({"segments": []}, ("speakers",))
