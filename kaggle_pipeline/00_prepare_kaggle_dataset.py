import argparse
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = BASE_DIR / "data" / "kaggle"
OUTPUT_DIR = BASE_DIR / "generated"

REQUIRED_FILES = [
    "users.csv",
    "movies.csv",
    "watch_history.csv",
    "search_logs.csv",
    "recommendation_logs.csv",
    "reviews.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Kaggle CSV files for the churn prediction pipeline."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory with Kaggle CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Project directory where normalized CSV files will be stored.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    missing = [name for name in REQUIRED_FILES if not (input_dir / name).exists()]
    if missing:
        missing_text = "\n".join(f"  - {name}" for name in missing)
        raise FileNotFoundError(
            f"Kaggle dataset files were not found in {input_dir}:\n{missing_text}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:
        source = input_dir / name
        target = output_dir / name
        shutil.copy2(source, target)
        print(f"{source.name} -> {target}")

    print(f"Prepared Kaggle dataset in {output_dir}")


if __name__ == "__main__":
    main()
