import os

import pytest

from predict import predict_audio, PredictionError


def test_predict_raises_for_missing_model(tmp_path):
    fake_model = tmp_path / "missing_model.keras"
    fake_encoder = tmp_path / "missing_encoder.pkl"
    fake_audio = tmp_path / "missing.wav"

    with pytest.raises(PredictionError):
        predict_audio(str(fake_audio), str(fake_model), str(fake_encoder))
