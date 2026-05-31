import runpy
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
USER_MART = BASE_DIR / "generated" / "superset" / "user_churn_mart.csv"


def main() -> None:
    if not USER_MART.exists():
        raise FileNotFoundError(
            "The user-level Superset mart is missing. Run model training first "
            "so that `generated/superset/user_churn_mart.csv` is available."
        )
    runpy.run_path(str(BASE_DIR / "calibrate_marketing_risk_scenario.py"), run_name="__main__")


if __name__ == "__main__":
    main()
