import argparse
import json
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau, TensorBoard)
from tensorflow.keras.layers import (BatchNormalization, Bidirectional, Conv1D,
                                     Dense, Dropout, GlobalAveragePooling1D,
                                     InputLayer, LSTM, MaxPooling1D)
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

from config import (DATASET_PATH, LABEL_ENCODER_FILE, LOG_DIR, MAX_PAD_LEN,
                    MODEL_SAVE_DIR, MODEL_TYPES, N_MFCC, SUPPORTED_EMOTIONS)
from utils.feature_extraction import extract_features, get_label_from_path
from utils.label_utils import parse_ravdess_label, save_label_encoder
from utils.logger import logger


class DatasetError(Exception):
    pass


def setup_tf() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info("GPU devices found: %s", gpus)
        except RuntimeError as exc:
            logger.warning("Failed to configure GPU memory growth: %s", exc)
    else:
        logger.warning("No GPU detected. Training will run on CPU.")


def collect_audio_files(dataset_path: Path) -> List[Path]:
    if not dataset_path.exists():
        raise DatasetError(f"Dataset path not found: {dataset_path}")

    files = [p for p in dataset_path.rglob("*.wav") if p.is_file()]
    if not files:
        raise DatasetError("No audio files were found in the dataset directory.")
    return sorted(files)


def build_model(input_shape: Tuple[int, int], num_classes: int) -> tf.keras.Model:
    model = Sequential(
        [
            InputLayer(input_shape=input_shape),
            Conv1D(64, kernel_size=5, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.25),
            Conv1D(128, kernel_size=3, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.25),
            GlobalAveragePooling1D(),
            Dense(128, activation="relu"),
            Dropout(0.4),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_lstm_model(input_shape: Tuple[int, int], num_classes: int) -> tf.keras.Model:
    model = Sequential(
        [
            InputLayer(input_shape=input_shape),
            Conv1D(64, kernel_size=5, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            Conv1D(128, kernel_size=3, activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            Bidirectional(LSTM(128, return_sequences=False)),
            Dropout(0.4),
            Dense(128, activation="relu"),
            Dropout(0.4),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_data(file_paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    feature_list = []
    label_list = []
    for file_path in file_paths:
        try:
            emotion = parse_ravdess_label(str(file_path))
            if emotion not in SUPPORTED_EMOTIONS:
                logger.warning("Skipping unsupported emotion for file: %s", file_path)
                continue
            features = extract_features(str(file_path))
            feature_list.append(features)
            label_list.append(emotion)
        except Exception as exc:
            logger.warning("Error loading file %s: %s", file_path, exc)
            continue

    if not feature_list or not label_list:
        raise DatasetError("No valid feature examples were generated from the dataset.")

    X = np.stack(feature_list)
    y = np.array(label_list)
    return X, y


def scale_features(X_train: np.ndarray, X_val: np.ndarray) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    n_samples, steps, features = X_train.shape
    X_train_flat = X_train.reshape(-1, features)
    scaler.fit(X_train_flat)
    X_train_scaled = scaler.transform(X_train_flat).reshape(n_samples, steps, features)

    n_val = X_val.shape[0]
    X_val_scaled = scaler.transform(X_val.reshape(-1, features)).reshape(n_val, steps, features)
    return X_train_scaled, X_val_scaled, scaler


def plot_history(history: tf.keras.callbacks.History, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(10, 10))
    ax[0].plot(history.history["loss"], label="train_loss")
    ax[0].plot(history.history["val_loss"], label="val_loss")
    ax[0].set_title("Model Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].legend()

    ax[1].plot(history.history["accuracy"], label="train_accuracy")
    ax[1].plot(history.history["val_accuracy"], label="val_accuracy")
    ax[1].set_title("Model Accuracy")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy")
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png")
    plt.close(fig)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title="Confusion Matrix",
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = matrix.max() / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, format(matrix[i, j], "d"), ha="center", va="center", color="white" if matrix[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)


def run_training(args: argparse.Namespace) -> None:
    setup_tf()
    logger.info("Starting training pipeline with dataset %s", args.dataset_path)
    files = collect_audio_files(Path(args.dataset_path))
    X, y = load_data(files)
    encoder = LabelEncoder()
    encoder.fit(y)
    y_encoded = encoder.transform(y)
    y_one_hot = to_categorical(y_encoded)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_one_hot,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    X_train, X_test, scaler = scale_features(X_train, X_test)

    num_classes = len(encoder.classes_)
    input_shape = X_train.shape[1:]

    if args.model_type == "cnn":
        model = build_model(input_shape, num_classes)
        model_name = "speech_emotion_cnn"
    else:
        model = build_cnn_lstm_model(input_shape, num_classes)
        model_name = "speech_emotion_cnn_lstm"

    model.summary()

    checkpoint_path = Path(args.output_dir) / f"{model_name}.keras"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ModelCheckpoint(str(checkpoint_path), monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        TensorBoard(log_dir=str(LOG_DIR / "tensorboard"), histogram_freq=1),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    plot_history(history, Path(args.output_dir))
    save_label_encoder(encoder, Path(args.output_dir) / "label_encoder.pkl")
    with open(Path(args.output_dir) / "feature_scaler.pkl", "wb") as scaler_file:
        pickle.dump(scaler, scaler_file)
    with open(Path(args.output_dir) / "training_history.json", "w", encoding="utf-8") as history_file:
        json.dump(history.history, history_file, indent=2)

    predictions = model.predict(X_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = np.argmax(y_test, axis=1)

    save_confusion_matrix(y_true, y_pred, encoder.classes_.tolist(), Path(args.output_dir))
    report = classification_report(y_true, y_pred, target_names=encoder.classes_.tolist())
    with open(Path(args.output_dir) / "classification_report.txt", "w", encoding="utf-8") as report_file:
        report_file.write(report)

    logger.info("Training complete. Model saved to %s", checkpoint_path)
    logger.info("Classification report:\n%s", report)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train speech emotion recognition models.")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=str(DATASET_PATH),
        help="Path to the dataset root containing WAV audio files.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=MODEL_TYPES,
        default="cnn_lstm",
        help="Model type to train.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODEL_SAVE_DIR),
        help="Directory where trained models and artifacts are saved.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for training.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    try:
        run_training(args)
    except Exception as exc:
        logger.exception("Training pipeline failed: %s", exc)
        raise
