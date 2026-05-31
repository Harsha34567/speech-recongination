import os
import tempfile
import wave

import numpy as np
from utils.feature_extraction import extract_features, load_audio


def generate_sine_wave(file_path: str, duration: float = 1.0, sample_rate: int = 22050) -> None:
    frequency = 440.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    with wave.open(file_path, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes((audio * 32767).astype(np.int16).tobytes())


def test_load_audio_and_extract_features(tmp_path):
    file_path = tmp_path / "test_tone.wav"
    generate_sine_wave(str(file_path))

    audio, sr = load_audio(str(file_path))
    assert sr == 22050
    assert audio.ndim == 1
    assert audio.size > 0

    features = extract_features(str(file_path))
    assert features.ndim == 2
    assert features.shape[0] > 0
    assert features.shape[1] > 0
