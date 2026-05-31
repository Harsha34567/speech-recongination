import argparse
from collections import Counter
from pathlib import Path
from typing import List

from config import DATASET_PATH, SUPPORTED_EMOTIONS
from utils.label_utils import parse_ravdess_label


class DatasetValidationError(Exception):
    pass


def find_audio_files(dataset_path: Path) -> List[Path]:
    if not dataset_path.exists():
        raise DatasetValidationError(f"Dataset path not found: {dataset_path}")

    files = sorted(dataset_path.rglob("*.wav"))
    if not files:
        raise DatasetValidationError(
            f"No WAV audio files were found under the dataset path: {dataset_path}"
        )
    return files


def validate_dataset_files(file_paths: List[Path]) -> dict:
    invalid_files = []
    unsupported_labels = []
    counts = Counter()

    for file_path in file_paths:
        emotion = parse_ravdess_label(str(file_path))
        if emotion is None:
            invalid_files.append(str(file_path))
            continue
        if emotion not in SUPPORTED_EMOTIONS:
            unsupported_labels.append((str(file_path), emotion))
            continue
        counts[emotion] += 1

    return {
        "total_files": len(file_paths),
        "valid_count": sum(counts.values()),
        "invalid_files": invalid_files,
        "unsupported_labels": unsupported_labels,
        "label_counts": counts,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the RAVDESS dataset installation and file naming."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=str(DATASET_PATH),
        help="Path to the dataset directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    dataset_path = Path(args.dataset_path).expanduser().resolve()

    print(f"Validating dataset path: {dataset_path}")

    try:
        file_paths = find_audio_files(dataset_path)
    except DatasetValidationError as exc:
        print(f"ERROR: {exc}")
        return 1

    results = validate_dataset_files(file_paths)
    print(f"Found {results['total_files']} WAV file(s) in the dataset.")
    print(f"Valid emotion files: {results['valid_count']}")
    print("Supported emotions:")
    for emotion in sorted(SUPPORTED_EMOTIONS):
        print(f"  - {emotion}: {results['label_counts'].get(emotion, 0)} file(s)")

    if results["invalid_files"]:
        print("\nInvalid file names detected (not RAVDESS-style):")
        for path in results["invalid_files"][:20]:
            print(f"  - {path}")

    if results["unsupported_labels"]:
        print("\nUnsupported emotion labels detected:")
        for path, emotion in results["unsupported_labels"][:20]:
            print(f"  - {path} -> {emotion}")

    if results["invalid_files"] or results["unsupported_labels"]:
        print("\nDataset validation failed. Fix the invalid filenames or unsupported labels.")
        return 1

    print("\nDataset validation passed. The dataset is correctly installed.")
    print(
        "Make sure your data is placed under the dataset directory and uses RAVDESS filenames like 03-01-05-01-02-01-12.wav."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
