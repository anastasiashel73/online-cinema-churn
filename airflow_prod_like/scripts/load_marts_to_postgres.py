import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


BASE_DIR = Path(os.getenv("PROJECT_DIR", Path(__file__).resolve().parents[2]))
SUPERSET_DIR = BASE_DIR / "generated" / "superset"


def main() -> None:
    postgres_uri = os.environ["CHURN_POSTGRES_URI"]
    engine = create_engine(postgres_uri)
    mart_files = sorted(SUPERSET_DIR.glob("*.csv"))
    if not mart_files:
        raise FileNotFoundError(f"No mart CSV files found in {SUPERSET_DIR}")

    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS mart"))

    for path in mart_files:
        table_name = path.stem
        df = pd.read_csv(path)
        df.to_sql(table_name, engine, schema="mart", if_exists="replace", index=False, chunksize=5000)
        print(f"mart.{table_name}: {len(df)} rows loaded")


if __name__ == "__main__":
    main()
