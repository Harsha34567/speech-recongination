import os
import tempfile
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

from config import (DEFAULT_MODEL_FILE, LABEL_ENCODER_FILE, MAX_UPLOAD_SIZE_MB,
                    MODEL_SAVE_DIR, MODEL_TYPES, SCALER_FILE)
from utils.feature_extraction import AudioProcessingError, extract_features
from utils.label_utils import load_label_encoder, sanitize_filename
from utils.logger import logger


@st.cache_resource
def load_resources(model_path: str, encoder_path: str, scaler_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Label encoder not found at {encoder_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Feature scaler not found at {scaler_path}")

    model = load_model(model_path)
    encoder = load_label_encoder(encoder_path)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, encoder, scaler


SUPPORTED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg", ".aac"]


def get_model_location(model_type: str) -> str:
    model_name = "speech_emotion_cnn.keras" if model_type == "cnn" else "speech_emotion_cnn_lstm.keras"
    path = Path(MODEL_SAVE_DIR) / model_name
    return str(path)




def validate_upload(uploaded_file) -> Tuple[bool, str]:
    if uploaded_file is None:
        return False, "No file uploaded."
    if not any(uploaded_file.name.lower().endswith(ext) for ext in SUPPORTED_AUDIO_EXTENSIONS):
        return False, f"Please upload a supported audio file: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}"
    if uploaded_file.size > MAX_UPLOAD_SIZE_MB * 1_048_576:
        return False, f"File size must be under {MAX_UPLOAD_SIZE_MB} MB."
    return True, ""


def main():
    st.set_page_config(
        page_title="Speech Emotion Recognition",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    st.title("🎤 Speech Emotion Recognition")
    st.markdown("Upload an audio file (wav, mp3, mp4, m4a, flac, ogg, aac) to detect emotion from speech.")

    # Hide sidebar
    st.markdown("""
        <style>
            [data-testid="stSidebar"] {
                display: none;
            }
        </style>
    """, unsafe_allow_html=True)

    # Hide Streamlit default menu and footer
    hide_st_style = """
        <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
        </style>
    """
    st.markdown(hide_st_style, unsafe_allow_html=True)

    model_type = st.selectbox("Select model architecture", ["cnn_lstm", "cnn"], index=0)
    model_path = get_model_location(model_type)

    st.subheader("📁 Upload audio file")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=[ext.lstrip(".") for ext in SUPPORTED_AUDIO_EXTENSIONS]
    )

    if uploaded_file is not None:
        valid, message = validate_upload(uploaded_file)
        if not valid:
            st.error(message, icon="⚠️")
            return

        file_name = sanitize_filename(uploaded_file.name)
        
        # Get the file extension
        file_ext = Path(file_name).suffix
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_file.write(uploaded_file.read())
            temp_file_path = temp_file.name

        st.audio(temp_file_path)

        if st.button("🔍 Predict Emotion", type="primary"):
            try:
                model, encoder, scaler = load_resources(model_path, LABEL_ENCODER_FILE, SCALER_FILE)
                features = extract_features(temp_file_path)
                
                # Scale features
                n_samples, steps, features_dim = 1, features.shape[0], features.shape[1]
                features_flat = features.reshape(-1, features_dim)
                features_scaled = scaler.transform(features_flat).reshape(n_samples, steps, features_dim)
                
                prediction = model.predict(features_scaled, verbose=0)[0]
                best_label = encoder.inverse_transform([int(prediction.argmax())])[0]
                confidence = float(prediction.max() * 100)
                
                st.divider()
                st.success(f"## 🎭 Predicted Emotion: **{best_label}**")
                st.metric("Confidence", f"{confidence:.1f}%")
            except FileNotFoundError as exc:
                logger.error("Resource load error: %s", exc)
                st.error("Model not found. Please train the model first.", icon="❌")
            except AudioProcessingError as exc:
                logger.error("Audio processing failed: %s", exc)
                st.error("Could not process the audio file.", icon="❌")
            except Exception as exc:
                logger.exception("Unexpected error in Streamlit app: %s", exc)
                st.error("An unexpected error occurred.", icon="❌")
            finally:
                try:
                    os.remove(temp_file_path)
                except OSError:
                    pass


if __name__ == "__main__":
    main()
