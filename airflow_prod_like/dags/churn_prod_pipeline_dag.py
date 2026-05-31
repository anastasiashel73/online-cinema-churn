from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator


PROJECT_DIR = Path(os.getenv("PROJECT_DIR", "/opt/airflow/project"))
PYTHON = os.getenv("PIPELINE_PYTHON", "python")

default_args = {
    "owner": "vkr",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def command(script: str) -> str:
    return f"cd {PROJECT_DIR} && {PYTHON} {script}"


with DAG(
    dag_id="online_cinema_churn_prod_pipeline",
    description="Production-like churn scoring pipeline: Kaggle CSV -> PostgreSQL -> ML scoring -> marts -> Superset.",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule_interval="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["vkr", "churn", "superset", "postgres"],
) as dag:
    validate_kaggle_files = BashOperator(
        task_id="validate_kaggle_files",
        bash_command=command("airflow_prod_like/scripts/validate_kaggle_files.py"),
    )

    load_raw_to_postgres = BashOperator(
        task_id="load_raw_to_postgres",
        bash_command=command("airflow_prod_like/scripts/load_raw_to_postgres.py"),
    )

    export_raw_to_generated = BashOperator(
        task_id="export_raw_to_generated",
        bash_command=command("airflow_prod_like/scripts/export_raw_to_generated.py"),
    )

    train_models = BashOperator(
        task_id="train_models",
        bash_command=f"cd {PROJECT_DIR} && FEATURE_MODE=no_leakage {PYTHON} kaggle_pipeline/01_train_models.py",
        execution_timeout=timedelta(hours=2),
    )

    calibrate_risk_segments = BashOperator(
        task_id="calibrate_risk_segments",
        bash_command=command("kaggle_pipeline/02_calibrate_risk_segments.py"),
    )

    build_superset_marts = BashOperator(
        task_id="build_superset_marts",
        bash_command=command("kaggle_pipeline/03_build_superset_marts.py"),
    )

    load_marts_to_postgres = BashOperator(
        task_id="load_marts_to_postgres",
        bash_command=command("airflow_prod_like/scripts/load_marts_to_postgres.py"),
    )

    smoke_check_postgres_marts = BashOperator(
        task_id="smoke_check_postgres_marts",
        bash_command=command("airflow_prod_like/scripts/smoke_check_postgres_marts.py"),
    )

    (
        validate_kaggle_files
        >> load_raw_to_postgres
        >> export_raw_to_generated
        >> train_models
        >> calibrate_risk_segments
        >> build_superset_marts
        >> load_marts_to_postgres
        >> smoke_check_postgres_marts
    )
