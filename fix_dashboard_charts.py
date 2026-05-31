import json
from pathlib import Path

from superset.app import create_app


def main():
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice
        
        # Get the clean dashboard
        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "clean-churn-dashboard")
            .one()
        )
        
        # Clear existing charts
        dashboard.slices = []
        
        # Create very simple and safe charts
        charts = []
        
        # Chart 1: Simple user count
        chart1 = Slice()
        chart1.slice_name = "Всего пользователей"
        chart1.datasource_id = 1  # user_churn_mart
        chart1.datasource_type = "table"
        chart1.viz_type = "big_number_total"
        chart1.params = json.dumps({
            "datasource": "1__table",
            "viz_type": "big_number_total",
            "metric": {
                "label": "Users",
                "expressionType": "SQL",
                "sqlExpression": "COUNT(*)"
            },
            "y_axis_format": ",.0f"
        }, ensure_ascii=False)
        charts.append(chart1)
        
        # Chart 2: Simple table with basic columns
        chart2 = Slice()
        chart2.slice_name = "Пользователи по сегментам"
        chart2.datasource_id = 1  # user_churn_mart
        chart2.datasource_type = "table"
        chart2.viz_type = "table"
        chart2.params = json.dumps({
            "datasource": "1__table",
            "viz_type": "table",
            "all_columns": [
                "risk_band",
                "subscription_plan",
                "primary_device"
            ],
            "groupby": ["risk_band", "subscription_plan", "primary_device"],
            "metrics": [
                {
                    "label": "Users",
                    "expressionType": "SQL",
                    "sqlExpression": "COUNT(*)"
                }
            ],
            "row_limit": 20
        }, ensure_ascii=False)
        charts.append(chart2)
        
        # Chart 3: Simple pie chart
        chart3 = Slice()
        chart3.slice_name = "Распределение по тарифам"
        chart3.datasource_id = 1  # user_churn_mart
        chart3.datasource_type = "table"
        chart3.viz_type = "pie"
        chart3.params = json.dumps({
            "datasource": "1__table",
            "viz_type": "pie",
            "groupby": ["subscription_plan"],
            "metrics": [
                {
                    "label": "Users",
                    "expressionType": "SQL",
                    "sqlExpression": "COUNT(*)"
                }
            ],
            "row_limit": 10,
            "pie_label_type": "key"
        }, ensure_ascii=False)
        charts.append(chart3)
        
        # Add all charts to dashboard
        for chart in charts:
            db.session.add(chart)
        
        db.session.flush()
        dashboard.slices = charts
        
        # Simple layout
        dashboard.position_json = json.dumps({
            "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
            "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": ["ROW_1", "ROW_2"]},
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
                    "chartId": charts[0].id,
                    "height": 20,
                    "sliceName": charts[0].slice_name,
                    "width": 12,
                    "uuid": str(charts[0].uuid)
                }
            },
            "ROW_2": {
                "type": "ROW",
                "id": "ROW_2",
                "children": ["COL_2_1", "COL_2_2"],
                "parents": ["ROOT_ID", "GRID_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "COL_2_1": {
                "type": "COLUMN",
                "id": "COL_2_1",
                "children": ["CHART_2"],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2"],
                "meta": {"background": "BACKGROUND_TRANSPARENT", "width": 6}
            },
            "CHART_2": {
                "type": "CHART",
                "id": "CHART_2",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2", "COL_2_1"],
                "meta": {
                    "chartId": charts[1].id,
                    "height": 40,
                    "sliceName": charts[1].slice_name,
                    "width": 12,
                    "uuid": str(charts[1].uuid)
                }
            },
            "COL_2_2": {
                "type": "COLUMN",
                "id": "COL_2_2",
                "children": ["CHART_3"],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2"],
                "meta": {"background": "BACKGROUND_TRANSPARENT", "width": 6}
            },
            "CHART_3": {
                "type": "CHART",
                "id": "CHART_3",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2", "COL_2_2"],
                "meta": {
                    "chartId": charts[2].id,
                    "height": 40,
                    "sliceName": charts[2].slice_name,
                    "width": 12,
                    "uuid": str(charts[2].uuid)
                }
            },
            "DASHBOARD_VERSION_KEY": "v2"
        }, ensure_ascii=False)
        
        db.session.commit()
        
        print("✅ Fixed dashboard with simple charts!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"Charts: {len(charts)}")
        print("\n📊 Charts created:")
        for chart in charts:
            print(f"  - {chart.slice_name} ({chart.viz_type})")
        print(f"\n🔗 Dashboard URL: /superset/dashboard/clean-churn-dashboard/")


if __name__ == "__main__":
    main()