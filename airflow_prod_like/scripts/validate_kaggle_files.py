import os
from pathlib import Path

import pandas as pd


REQUIRED_FILES = {
    "users.csv": ["user_id"],
    "movies.csv": ["movie_id"],
    "watch_history.csv": ["user_id", "movie_id"],
    "search_logs.csv": ["user_id"],
    "recommendation_logs.csv": ["user_id"],
    "reviews.csv": ["user_id"],
}


def main() -> None:
    data_dir = Path(os.getenv("KAGGLE_DATA_DIR", "data/kaggle")).expanduser().resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Kaggle data directory does not exist: {data_dir}")

    for file_name, required_columns in REQUIRED_FILES.items():
        path = data_dir / file_name
        if not path.exists():
            raise FileNotFoundError(f"Required Kaggle file is missing: {path}")
        sample = pd.read_csv(path, nrows=20)
        missing_columns = [col for col in required_columns if col not in sample.columns]
        if missing_columns:
            raise ValueError(f"{file_name}: missing columns {missing_columns}")
        print(f"{file_name}: ok, columns={len(sample.columns)}")

    print("Kaggle dataset validation passed.")


if __name__ == "__main__":
    main()
