import json
import uuid
from pathlib import Path

from superset.app import create_app


def main():
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.models.core import Database
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice
        
        # Get the database
        database = (
            db.session.query(Database)
            .filter(Database.database_name == "VKR Churn Marketing Mart")
            .one()
        )
        
        # Get the clean dashboard
        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "clean-churn-dashboard")
            .one()
        )
        
        # Create simple charts using direct SQL
        charts = []
        
        # Chart 1: User count by risk band (pie chart)
        chart1 = Slice()
        chart1.slice_name = "Пользователи по риск-сегментам"
        chart1.datasource_id = 1  # user_churn_mart
        chart1.datasource_type = "table"
        chart1.viz_type = "pie"
        chart1.params = json.dumps({
            "datasource": "1__table",
            "viz_type": "pie",
            "groupby": ["risk_band"],
            "metric": {
                "label": "Users",
                "expressionType": "SQL",
                "sqlExpression": "COUNT(*)"
            },
            "row_limit": 100,
            "pie_label_type": "key",
            "donut": True,
            "color_scheme": "bnbColors"
        }, ensure_ascii=False)
        charts.append(chart1)
        
        # Chart 2: Revenue at risk by subscription plan (bar chart)
        chart2 = Slice()
        chart2.slice_name = "Выручка под риском по тарифам"
        chart2.datasource_id = 1  # user_churn_mart
        chart2.datasource_type = "table"
        chart2.viz_type = "bar"
        chart2.params = json.dumps({
            "datasource": "1__table",
            "viz_type": "bar",
            "groupby": ["subscription_plan"],
            "metric": {
                "label": "Revenue at Risk",
                "expressionType": "SQL",
                "sqlExpression": "SUM(revenue_at_risk)"
            },
            "row_limit": 100,
            "color_scheme": "bnbColors",
            "y_axis_format": "$,.0f"
        }, ensure_ascii=False)
        charts.append(chart2)
        
        # Chart 3: Top 10 users by risk score (table)
        chart3 = Slice()
        chart3.slice_name = "Топ-10 пользователей по риску"
        chart3.datasource_id = 1  # user_churn_mart
        chart3.datasource_type = "table"
        chart3.viz_type = "table"
        chart3.params = json.dumps({
            "datasource": "1__table",
            "viz_type": "table",
            "all_columns": [
                "user_id",
                "subscription_plan",
                "business_risk_score",
                "risk_band",
                "revenue_at_risk"
            ],
            "order_by_cols": [{"column": "business_risk_score", "direction": "desc"}],
            "row_limit": 10
        }, ensure_ascii=False)
        charts.append(chart3)
        
        # Chart 4: Churn rate by device (pie chart)
        chart4 = Slice()
        chart4.slice_name = "Отток по устройствам"
        chart4.datasource_id = 2  # segment_metrics
        chart4.datasource_type = "table"
        chart4.viz_type = "pie"
        chart4.params = json.dumps({
            "datasource": "2__table",
            "viz_type": "pie",
            "groupby": ["segment_value"],
            "metric": {
                "label": "Churn Rate",
                "expressionType": "SQL",
                "sqlExpression": "AVG(actual_churn_rate)"
            },
            "row_limit": 100,
            "adhoc_filters": [
                {
                    "clause": "WHERE",
                    "expressionType": "SIMPLE",
                    "subject": "segment_type",
                    "operator": "==",
                    "comparator": "primary_device"
                }
            ],
            "pie_label_type": "key_percent",
            "donut": True,
            "color_scheme": "googleColors",
            "number_format": ".1%"
        }, ensure_ascii=False)
        charts.append(chart4)
        
        # Add all charts to dashboard
        for chart in charts:
            db.session.add(chart)
        
        db.session.flush()
        dashboard.slices = charts
        
        # Update dashboard layout
        dashboard.position_json = json.dumps({
            "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
            "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": ["ROW_1", "ROW_2"]},
            "ROW_1": {
                "type": "ROW",
                "id": "ROW_1",
                "children": ["COL_1_1", "COL_1_2"],
                "parents": ["ROOT_ID", "GRID_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "COL_1_1": {
                "type": "COLUMN",
                "id": "COL_1_1",
                "children": ["CHART_1"],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_1"],
                "meta": {"background": "BACKGROUND_TRANSPARENT", "width": 6}
            },
            "CHART_1": {
                "type": "CHART",
                "id": "CHART_1",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_1", "COL_1_1"],
                "meta": {
                    "chartId": charts[0].id,
                    "height": 40,
                    "sliceName": charts[0].slice_name,
                    "width": 12,
                    "uuid": str(charts[0].uuid)
                }
            },
            "COL_1_2": {
                "type": "COLUMN",
                "id": "COL_1_2",
                "children": ["CHART_2"],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_1"],
                "meta": {"background": "BACKGROUND_TRANSPARENT", "width": 6}
            },
            "CHART_2": {
                "type": "CHART",
                "id": "CHART_2",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_1", "COL_1_2"],
                "meta": {
                    "chartId": charts[1].id,
                    "height": 40,
                    "sliceName": charts[1].slice_name,
                    "width": 12,
                    "uuid": str(charts[1].uuid)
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
                "children": ["CHART_3"],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2"],
                "meta": {"background": "BACKGROUND_TRANSPARENT", "width": 6}
            },
            "CHART_3": {
                "type": "CHART",
                "id": "CHART_3",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2", "COL_2_1"],
                "meta": {
                    "chartId": charts[2].id,
                    "height": 40,
                    "sliceName": charts[2].slice_name,
                    "width": 12,
                    "uuid": str(charts[2].uuid)
                }
            },
            "COL_2_2": {
                "type": "COLUMN",
                "id": "COL_2_2",
                "children": ["CHART_4"],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2"],
                "meta": {"background": "BACKGROUND_TRANSPARENT", "width": 6}
            },
            "CHART_4": {
                "type": "CHART",
                "id": "CHART_4",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "ROW_2", "COL_2_2"],
                "meta": {
                    "chartId": charts[3].id,
                    "height": 40,
                    "sliceName": charts[3].slice_name,
                    "width": 12,
                    "uuid": str(charts[3].uuid)
                }
            },
            "DASHBOARD_VERSION_KEY": "v2"
        }, ensure_ascii=False)
        
        db.session.commit()
        
        print("✅ Basic charts added to clean dashboard!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"Charts added: {len(charts)}")
        print("\n📊 Charts created:")
        for chart in charts:
            print(f"  - {chart.slice_name} ({chart.viz_type})")
        print(f"\n🔗 Dashboard URL: /superset/dashboard/clean-churn-dashboard/")


if __name__ == "__main__":
    main()