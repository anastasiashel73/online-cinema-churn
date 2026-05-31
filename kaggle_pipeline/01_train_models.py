import os
import runpy
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    "users.csv",
    "movies.csv",
    "watch_history.csv",
    "search_logs.csv",
    "recommendation_logs.csv",
    "reviews.csv",
]


def validate_input() -> None:
    missing = [name for name in REQUIRED_FILES if not (BASE_DIR / "generated" / name).exists()]
    if missing:
        missing_text = "\n".join(f"  - generated/{name}" for name in missing)
        raise FileNotFoundError(
            "Prepared Kaggle CSV files are missing. Run "
            "`python kaggle_pipeline/00_prepare_kaggle_dataset.py` first.\n"
            f"{missing_text}"
        )


def main() -> None:
    validate_input()
    os.environ.setdefault("FEATURE_MODE", "profile_only")
    runpy.run_path(str(BASE_DIR / "train_churn.py"), run_name="__main__")


if __name__ == "__main__":
    main()
