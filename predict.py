import argparse
import os
import pickle
from pathlib import Path
from typing import Dict, Any

import numpy as np
from tensorflow.keras.models import load_model

from config import DEFAULT_MODEL_FILE, LABEL_ENCODER_FILE, SCALER_FILE
from utils.feature_extraction import AudioProcessingError, extract_features
from utils.label_utils import load_label_encoder
from utils.logger import logger


class PredictionError(Exception):
    pass


def predict_audio(file_path: str, model_path: str = DEFAULT_MODEL_FILE, encoder_path: str = LABEL_ENCODER_FILE, scaler_path: str = SCALER_FILE) -> Dict[str, Any]:
    if not os.path.exists(file_path):
        raise PredictionError(f"Audio file not found: {file_path}")
    if not os.path.exists(model_path):
        raise PredictionError(f"Trained model not found: {model_path}")
    if not os.path.exists(encoder_path):
        raise PredictionError(f"Label encoder file not found: {encoder_path}")
    if not os.path.exists(scaler_path):
        raise PredictionError(f"Feature scaler file not found: {scaler_path}")

    try:
        model = load_model(model_path)
    except Exception as exc:
        logger.exception("Failed to load model at %s", model_path)
        raise PredictionError(f"Unable to load model from {model_path}") from exc

    try:
        encoder = load_label_encoder(encoder_path)
    except Exception as exc:
        logger.exception("Failed to load label encoder at %s", encoder_path)
        raise PredictionError(f"Unable to load label encoder from {encoder_path}") from exc

    try:
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    except Exception as exc:
        logger.exception("Failed to load feature scaler at %s", scaler_path)
        raise PredictionError(f"Unable to load feature scaler from {scaler_path}") from exc

    try:
        features = extract_features(file_path)
    except AudioProcessingError as exc:
        raise PredictionError(str(exc)) from exc

    if features.ndim != 2:
        raise PredictionError("Extracted features are not in the expected shape.")

    # Scale features
    n_samples, steps, features_dim = 1, features.shape[0], features.shape[1]
    features_flat = features.reshape(-1, features_dim)
    features_scaled = scaler.transform(features_flat).reshape(n_samples, steps, features_dim)
    model_input = features_scaled

    try:
        raw_predictions = model.predict(model_input, verbose=0)
        probabilities = raw_predictions[0]
    except Exception as exc:
        logger.exception("Model prediction failed for file %s", file_path)
        raise PredictionError("Prediction failure: invalid model or input shape.") from exc

    if probabilities.ndim > 1:
        probabilities = np.mean(probabilities, axis=tuple(range(probabilities.ndim - 1)))

    if probabilities.size != len(encoder.classes_):
        raise PredictionError("Prediction output size does not match label encoder classes.")

    predicted_index = int(np.argmax(probabilities))
    predicted_emotion = encoder.inverse_transform([predicted_index])[0]
    confidence = float(np.max(probabilities) * 100)
    result = {
        "predicted_emotion": predicted_emotion,
        "confidence": round(confidence, 2),
        "probabilities": {
            encoder.inverse_transform([i])[0]: round(float(probabilities[i]) * 100, 2)
            for i in range(len(probabilities))
        },
    }
    logger.info("Predicted %s with %.2f%% confidence for %s", predicted_emotion, confidence, file_path)
    return result


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict emotion from a WAV audio file.")
    parser.add_argument("--file", required=True, help="Path to WAV file to classify.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_FILE,
        help="Path to the trained model file.",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default=LABEL_ENCODER_FILE,
        help="Path to the saved label encoder file.",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default=SCALER_FILE,
        help="Path to the saved feature scaler file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    try:
        prediction = predict_audio(args.file, args.model, args.encoder, args.scaler)
        print(f"Predicted Emotion: {prediction['predicted_emotion']}")
        print(f"Confidence: {prediction['confidence']}%")
    except PredictionError as exc:
        print(f"Prediction failed: {exc}")
        raise
