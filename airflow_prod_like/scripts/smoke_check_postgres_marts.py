import os

from sqlalchemy import create_engine, text


REQUIRED_MARTS = [
    "user_churn_mart",
    "dashboard_risk_segment_summary",
    "dashboard_high_risk_features",
    "dashboard_driver_economics",
    "dashboard_lifecycle_value_matrix",
    "dashboard_priority_users",
]


def main() -> None:
    engine = create_engine(os.environ["CHURN_POSTGRES_URI"])
    with engine.connect() as conn:
        for table_name in REQUIRED_MARTS:
            result = conn.execute(text(f"SELECT COUNT(*) FROM mart.{table_name}"))
            row_count = result.scalar_one()
            if row_count == 0:
                raise ValueError(f"mart.{table_name} is empty")
            print(f"mart.{table_name}: {row_count} rows")

    print("PostgreSQL mart smoke check passed.")


if __name__ == "__main__":
    main()
