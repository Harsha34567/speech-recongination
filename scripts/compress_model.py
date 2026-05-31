import argparse
import gzip
import os
import shutil
from pathlib import Path

import tensorflow as tf
from utils.logger import logger


def compress_model_file(model_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_name = output_dir / model_path.stem
    compressed_path = Path(shutil.make_archive(str(archive_name), "gztar", root_dir=model_path.parent, base_dir=model_path.name))
    logger.info("Compressed model saved to %s", compressed_path)
    return compressed_path


def convert_to_tflite(model_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    tflite_path = output_dir / f"{model_path.stem}.tflite"
    try:
        model = tf.keras.models.load_model(model_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        logger.info("Converted model to TensorFlow Lite at %s", tflite_path)
    except Exception as exc:
        logger.exception("TFLite conversion failed: %s", exc)
        raise RuntimeError("Failed to convert model to TensorFlow Lite.") from exc
    return tflite_path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compress model files and optionally convert to TensorFlow Lite.")
    parser.add_argument("--model-path", required=True, help="Path to the trained model file.")
    parser.add_argument("--output-dir", type=str, default="saved_models", help="Directory to save compressed artifacts.")
    parser.add_argument(
        "--tflite",
        action="store_true",
        help="Convert the model to TFLite format after compression.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    compressed_path = compress_model_file(model_path, output_dir)
    print(f"Compressed model archive created: {compressed_path}")

    if args.tflite:
        tflite_path = convert_to_tflite(model_path, output_dir)
        print(f"TFLite model created: {tflite_path}")
