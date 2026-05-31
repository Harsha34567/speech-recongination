import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = Path(os.getenv("DATASET_PATH", BASE_DIR / "dataset")).expanduser()
MODEL_SAVE_DIR = Path(os.getenv("MODEL_SAVE_DIR", BASE_DIR / "saved_models")).expanduser()
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs")).expanduser()

DATASET_PATH.mkdir(parents=True, exist_ok=True)
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "22050"))
AUDIO_DURATION = float(os.getenv("AUDIO_DURATION", "4.0"))
MAX_AUDIO_LENGTH = int(AUDIO_SAMPLE_RATE * AUDIO_DURATION)
N_MFCC = int(os.getenv("N_MFCC", "40"))
MAX_PAD_LEN = int(os.getenv("MAX_PAD_LEN", "173"))

SUPPORTED_EMOTIONS = [
    "Neutral",
    "Calm",
    "Happy",
    "Sad",
    "Angry",
    "Fear",
    "Surprise",
    "Disgust",
]

MODEL_TYPES = ["cnn", "cnn_lstm"]
DEFAULT_MODEL_TYPE = os.getenv("DEFAULT_MODEL_TYPE", "cnn_lstm")
DEFAULT_MODEL_FILE = os.getenv("DEFAULT_MODEL_FILE", str(MODEL_SAVE_DIR / "speech_emotion_cnn_lstm.keras"))
LABEL_ENCODER_FILE = os.getenv("LABEL_ENCODER_FILE", str(MODEL_SAVE_DIR / "label_encoder.pkl"))
SCALER_FILE = os.getenv("SCALER_FILE", str(MODEL_SAVE_DIR / "feature_scaler.pkl"))

MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
