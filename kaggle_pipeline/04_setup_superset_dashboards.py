import runpy
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

DASHBOARD_SCRIPTS = [
    "setup_superset_marketing_insights_dashboard.py",
    "setup_superset_marketing_reports_dashboard.py",
    "setup_superset_visual_insights_dashboard.py",
]


def main() -> None:
    for script_name in DASHBOARD_SCRIPTS:
        script_path = BASE_DIR / script_name
        print(f"Setting up dashboard assets from {script_name}...")
        runpy.run_path(str(script_path), run_name="__main__")

    print("Superset dashboards are ready:")
    print("  /superset/dashboard/vkr-marketing-insights-dashboard/")
    print("  /superset/dashboard/vkr-marketing-reports-dashboard/")
    print("  /superset/dashboard/vkr-visual-insights-dashboard/")


if __name__ == "__main__":
    main()
