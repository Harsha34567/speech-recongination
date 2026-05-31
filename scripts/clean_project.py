import shutil
from pathlib import Path

EXCLUDE_DIRS = {"dataset", "saved_models"}
TARGET_PATTERNS = [
    "**/__pycache__",
    "**/*.pyc",
    "**/*.pyo",
    "**/*.log",
    "**/.pytest_cache",
    "**/.ipynb_checkpoints",
    "**/*.h5",
    "**/*.keras",
    "**/*.tflite",
    "**/*.zip",
    "**/*.tar.gz",
]


def clean_working_tree(project_root: Path) -> None:
    for pattern in TARGET_PATTERNS:
        for path in project_root.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)

    for temp_dir in [project_root / "temp", project_root / "uploads"]:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    print("Project cleanup complete.")


if __name__ == "__main__":
    clean_working_tree(Path(__file__).resolve().parent.parent)
