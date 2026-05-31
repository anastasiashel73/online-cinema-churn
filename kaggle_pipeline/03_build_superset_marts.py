import runpy
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
USER_MART = BASE_DIR / "generated" / "superset" / "user_churn_mart.csv"


def main() -> None:
    if not USER_MART.exists():
        raise FileNotFoundError(
            "The calibrated user mart is missing. Run "
            "`python kaggle_pipeline/02_calibrate_risk_segments.py` first."
        )
    runpy.run_path(str(BASE_DIR / "build_superset_dashboard_marts.py"), run_name="__main__")


if __name__ == "__main__":
    main()
