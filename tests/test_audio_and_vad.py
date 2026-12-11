import numpy as np
import pytest
import soundfile as sf

from src.audio import SAMPLE_RATE, load_channels, load_mono
from src.segmentation import detect_speech, energy_vad


def test_stereo_file_is_resampled_and_keeps_channels(tmp_path, make_tone):
    left, right = make_tone(1.0), np.zeros(SAMPLE_RATE, dtype=np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([left, right], axis=1)[::1], SAMPLE_RATE)
    sf.write(tmp_path / "44k.wav", np.stack([left, right], axis=1), 44_100)

    channels = load_channels(tmp_path / "44k.wav")
    assert channels.shape[0] == 2
    assert abs(channels.shape[1] - int(SAMPLE_RATE * SAMPLE_RATE / 44_100)) <= 1
    mono = load_mono(path)
    assert mono.shape == (SAMPLE_RATE,)
    assert np.allclose(mono, (left + right) / 2, atol=1e-4)


@pytest.mark.parametrize("method", ["energy", "silero"])
def test_silence_and_empty_audio_have_no_speech(method, make_silence):
    assert detect_speech(make_silence(2.0), method) == []
    assert detect_speech(np.zeros(0, dtype=np.float32), method) == []


def test_energy_vad_joins_short_gaps_and_splits_long_ones(make_tone, make_silence):
    audio = np.concatenate(
        [make_silence(0.5), make_tone(0.5), make_silence(0.2), make_tone(0.5), make_silence(0.6), make_tone(0.5)]
    )
    segments = energy_vad(audio)
    assert len(segments) == 2
    assert segments[0].start == pytest.approx(0.5, abs=0.03)
    assert segments[0].end == pytest.approx(1.7, abs=0.03)
    assert segments[1].start == pytest.approx(2.3, abs=0.03)


def test_energy_vad_ignores_sound_more_than_30_db_below_peak(make_tone, make_silence):
    audio = np.concatenate([make_tone(1.0, amplitude=0.5), make_silence(0.5), make_tone(1.0, amplitude=0.005)])
    segments = energy_vad(audio)
    assert len(segments) == 1
    assert segments[0].end == pytest.approx(1.0, abs=0.03)
