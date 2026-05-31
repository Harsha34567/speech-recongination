import os
import pickle
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from typing import Iterable, List, Optional

from config import SUPPORTED_EMOTIONS

RAVDESS_EMOTION_MAP = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fear",
    "07": "Disgust",
    "08": "Surprise",
}


def parse_ravdess_label(file_path: str) -> Optional[str]:
    file_name = os.path.basename(file_path)
    if not file_name.lower().endswith(".wav"):
        return None
    parts = file_name.split("-")
    if len(parts) < 3:
        return None
    label_code = parts[2]
    emotion = RAVDESS_EMOTION_MAP.get(label_code)
    return emotion


def encode_labels(labels: Iterable[str]) -> LabelEncoder:
    encoder = LabelEncoder()
    encoder.fit(labels)
    return encoder


def save_label_encoder(encoder: LabelEncoder, file_path: str) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handler:
        pickle.dump(encoder, handler)


def load_label_encoder(file_path: str) -> LabelEncoder:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Label encoder file not found: {path}")
    with open(path, "rb") as handler:
        encoder = pickle.load(handler)
    return encoder


def sanitize_filename(filename: str) -> str:
    return os.path.basename(filename).replace("..", "").replace("/", "_").replace("\\", "_")


def validate_emotion_labels(labels: List[str]) -> List[str]:
    valid = [label for label in labels if label in SUPPORTED_EMOTIONS]
    return valid
