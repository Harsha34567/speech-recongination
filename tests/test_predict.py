import os
import tempfile
import wave

import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model

from predict import predict_audio
from utils.label_utils import save_label_encoder


def generate_sine_wave(file_path: str, duration: float = 1.0, sample_rate: int = 22050) -> None:
    frequency = 440.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    with wave.open(file_path, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes((audio * 32767).astype(np.int16).tobytes())


def test_predict_audio_returns_valid_output(tmp_path):
    model_path = tmp_path / "dummy_model.keras"
    encoder_path = tmp_path / "label_encoder.pkl"
    input_layer = Input(shape=(173, 182))
    output_layer = Dense(8, activation="softmax")(input_layer)
    model = Model(inputs=input_layer, outputs=output_layer)
    model.save(str(model_path), save_format="keras")

    encoder = LabelEncoder()
    encoder.fit(["Neutral", "Calm", "Happy", "Sad", "Angry", "Fear", "Surprise", "Disgust"])
    save_label_encoder(encoder, str(encoder_path))

    wav_path = tmp_path / "sample.wav"
    generate_sine_wave(str(wav_path))

    result = predict_audio(str(wav_path), str(model_path), str(encoder_path))
    assert "predicted_emotion" in result
    assert "confidence" in result
    assert 0 <= result["confidence"] <= 100
