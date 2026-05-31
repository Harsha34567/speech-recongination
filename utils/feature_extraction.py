import os
from typing import Tuple

import librosa
import numpy as np
from config import AUDIO_DURATION, AUDIO_SAMPLE_RATE, MAX_PAD_LEN, N_MFCC
from utils.logger import logger
from utils.label_utils import parse_ravdess_label


class AudioProcessingError(Exception):
    pass


def load_audio(file_path: str, sample_rate: int = AUDIO_SAMPLE_RATE, duration: float = AUDIO_DURATION) -> Tuple[np.ndarray, int]:
    if not os.path.exists(file_path):
        raise AudioProcessingError(f"Audio file does not exist: {file_path}")

    try:
        signal, sr = librosa.load(file_path, sr=sample_rate, mono=True, duration=duration)
    except Exception as exc:
        logger.error("Failed to load audio file %s: %s", file_path, exc)
        raise AudioProcessingError(f"Unable to load audio file: {file_path}") from exc

    if signal.size == 0:
        raise AudioProcessingError(f"Loaded audio file is empty: {file_path}")

    signal = normalize_audio(signal)
    signal = trim_silence(signal)
    signal = pad_or_trim(signal, sample_rate, duration)
    return signal, sr


def normalize_audio(signal: np.ndarray) -> np.ndarray:
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val
    return signal


def trim_silence(signal: np.ndarray, top_db: int = 25) -> np.ndarray:
    try:
        trimmed, _ = librosa.effects.trim(signal, top_db=top_db)
        return trimmed
    except Exception:
        return signal


def pad_or_trim(signal: np.ndarray, sample_rate: int, duration: float) -> np.ndarray:
    target_length = int(sample_rate * duration)
    if signal.shape[0] > target_length:
        return signal[:target_length]
    elif signal.shape[0] < target_length:
        return np.pad(signal, (0, target_length - signal.shape[0]), mode="constant")
    return signal


def pad_or_trim_feature(feature: np.ndarray, max_pad_len: int = MAX_PAD_LEN) -> np.ndarray:
    if feature.shape[1] < max_pad_len:
        padding = max_pad_len - feature.shape[1]
        return np.pad(feature, ((0, 0), (0, padding)), mode="constant")
    if feature.shape[1] > max_pad_len:
        return feature[:, :max_pad_len]
    return feature


def extract_mfcc(signal: np.ndarray, sample_rate: int, n_mfcc: int = N_MFCC, max_pad_len: int = MAX_PAD_LEN) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=n_mfcc)
    return pad_or_trim_feature(mfcc, max_pad_len)


def extract_features(file_path: str) -> np.ndarray:
    signal, sample_rate = load_audio(file_path)

    try:
        mfcc = extract_mfcc(signal, sample_rate)
        mel = librosa.feature.melspectrogram(y=signal, sr=sample_rate, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        chroma = librosa.feature.chroma_stft(y=signal, sr=sample_rate)
        zcr = librosa.feature.zero_crossing_rate(signal)
        rms = librosa.feature.rms(y=signal)

        mel_db = pad_or_trim_feature(mel_db)
        chroma = pad_or_trim_feature(chroma)
        zcr = pad_or_trim_feature(zcr)
        rms = pad_or_trim_feature(rms)

        features = np.vstack([mfcc, mel_db, chroma, zcr, rms])
        features = features.T
        return features.astype(np.float32)
    except Exception as exc:
        logger.error("Failed to extract features from %s: %s", file_path, exc)
        raise AudioProcessingError(f"Failed to extract audio features from file: {file_path}") from exc


def get_label_from_path(file_path: str) -> str:
    emotion = parse_ravdess_label(file_path)
    if emotion is None:
        raise AudioProcessingError(f"Unable to parse emotion label from filename: {file_path}")
    return emotion
