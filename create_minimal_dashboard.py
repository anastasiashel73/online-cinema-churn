import json
from pathlib import Path

from superset.app import create_app


def main():
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice
        
        # Create a new minimal dashboard
        dashboard = Dashboard(
            dashboard_title="📈 Minimal Churn Dashboard",
            slug="minimal-churn-dashboard",
        )
        db.session.add(dashboard)
        
        dashboard.uuid = str(uuid.uuid4())
        dashboard.published = True
        dashboard.description = """
        <div style="padding: 15px; background: #f0f2f5; border-radius: 8px;">
            <h3 style="color: #1a73e8; margin-top: 0;">📈 Minimal Churn Dashboard</h3>
            <p>Минимальный дашборд с базовыми визуализациями.</p>
        </div>
        """
        
        # Create just one simple chart
        chart = Slice()
        chart.slice_name = "Пользователи по риск-сегментам"
        chart.datasource_id = 1  # user_churn_mart
        chart.datasource_type = "table"
        chart.viz_type = "table"
        chart.params = json.dumps({
            "datasource": "1__table",
            "viz_type": "table",
            "all_columns": ["risk_band"],
            "groupby": ["risk_band"],
            "metrics": [
                {
                    "label": "Users",
                    "expressionType": "SQL",
                    "sqlExpression": "COUNT(*)"
                }
            ],
            "row_limit": 10
        }, ensure_ascii=False)
        
        db.session.add(chart)
        db.session.flush()
        
        dashboard.slices = [chart]
        
        # Simple layout
        dashboard.position_json = json.dumps({
            "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
            "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": ["ROW_1"]},
            "ROW_1": {
                "type": "ROW",
                "id": "ROW_1",
                "children": ["COL_1"],
                "parents": ["ROOT_ID", "GRID_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "COL_1": {
                "type": "COLUMN",
                "id": "COL_1",
                "children": ["CHART_1"],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_1"],
                "meta": {"background": "BACKGROUND_TRANSPARENT", "width": 12}
            },
            "CHART_1": {
                "type": "CHART",
                "id": "CHART_1",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_1", "COL_1"],
                "meta": {
                    "chartId": chart.id,
                    "height": 30,
                    "sliceName": chart.slice_name,
                    "width": 12,
                    "uuid": str(chart.uuid)
                }
            },
            "DASHBOARD_VERSION_KEY": "v2"
        }, ensure_ascii=False)
        
        dashboard.json_metadata = json.dumps({
            "refresh_frequency": 0,
            "expanded_slices": {},
            "timed_refresh_immune_slices": []
        }, ensure_ascii=False)
        
        db.session.commit()
        
        print("✅ Minimal dashboard created!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"URL: /superset/dashboard/minimal-churn-dashboard/")
        print(f"Chart: {chart.slice_name} ({chart.viz_type})")
        print("\n💡 This dashboard should work without any errors!")


if __name__ == "__main__":
    import uuid
    main()