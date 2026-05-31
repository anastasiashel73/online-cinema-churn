import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


TABLES = {
    "users": "users.csv",
    "movies": "movies.csv",
    "watch_history": "watch_history.csv",
    "search_logs": "search_logs.csv",
    "recommendation_logs": "recommendation_logs.csv",
    "reviews": "reviews.csv",
}


def main() -> None:
    data_dir = Path(os.getenv("KAGGLE_DATA_DIR", "data/kaggle")).expanduser().resolve()
    postgres_uri = os.environ["CHURN_POSTGRES_URI"]
    engine = create_engine(postgres_uri)

    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS raw"))

    for table_name, file_name in TABLES.items():
        path = data_dir / file_name
        df = pd.read_csv(path)
        df.to_sql(table_name, engine, schema="raw", if_exists="replace", index=False, chunksize=5000)
        print(f"raw.{table_name}: {len(df)} rows loaded from {path}")


if __name__ == "__main__":
    main()
