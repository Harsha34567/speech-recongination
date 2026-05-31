import argparse
import os
import zipfile
from pathlib import Path

import requests
from utils.logger import logger


def download_and_extract(url: str, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_path = target_dir / "dataset_download.zip"

    try:
        with requests.get(url, stream=True, timeout=30) as response:
            response.raise_for_status()
            with open(archive_path, "wb") as out_file:
                for chunk in response.iter_content(chunk_size=8192):
                    out_file.write(chunk)
        logger.info("Downloaded dataset archive to %s", archive_path)
    except Exception as exc:
        logger.exception("Dataset download failed: %s", exc)
        raise RuntimeError("Unable to download dataset archive.") from exc

    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            for member in archive.namelist():
                member_path = target_dir / member
                if not member_path.resolve().is_relative_to(target_dir.resolve()):
                    raise RuntimeError("Archive contains unsafe file paths.")
            archive.extractall(path=target_dir)
        logger.info("Extracted dataset archive to %s", target_dir)
    except Exception as exc:
        logger.exception("Failed to extract dataset archive: %s", exc)
        raise RuntimeError("Unable to extract dataset archive.") from exc
    finally:
        try:
            archive_path.unlink()
        except OSError:
            pass


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a dataset ZIP archive and extract it.")
    parser.add_argument("--url", required=True, help="Download URL for the dataset ZIP file.")
    parser.add_argument(
        "--target-dir",
        type=str,
        default="dataset",
        help="Directory where the dataset will be extracted.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    download_and_extract(args.url, Path(args.target_dir))
