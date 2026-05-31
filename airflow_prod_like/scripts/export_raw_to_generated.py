import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine


BASE_DIR = Path(os.getenv("PROJECT_DIR", Path(__file__).resolve().parents[2]))
OUTPUT_DIR = BASE_DIR / "generated"

TABLES = {
    "users": "users.csv",
    "movies": "movies.csv",
    "watch_history": "watch_history.csv",
    "search_logs": "search_logs.csv",
    "recommendation_logs": "recommendation_logs.csv",
    "reviews": "reviews.csv",
}


def main() -> None:
    postgres_uri = os.environ["CHURN_POSTGRES_URI"]
    engine = create_engine(postgres_uri)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for table_name, file_name in TABLES.items():
        df = pd.read_sql_table(table_name, engine, schema="raw")
        target = OUTPUT_DIR / file_name
        df.to_csv(target, index=False)
        print(f"raw.{table_name} -> {target}: {len(df)} rows")


if __name__ == "__main__":
    main()
