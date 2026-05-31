import json
import uuid
from pathlib import Path

from superset.app import create_app


def main():
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice
        
        # Create a simplified dashboard with basic charts
        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "vkr-churn-simple-dashboard")
            .one_or_none()
        )
        
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="📊 Simple Churn Analytics Dashboard",
                slug="vkr-churn-simple-dashboard",
            )
            db.session.add(dashboard)
        
        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.published = True
        dashboard.description = """
        <div style="padding: 20px; background: #f8f9fa; border-radius: 8px; margin-bottom: 20px;">
            <h2 style="color: #1a73e8; margin-bottom: 15px;">📊 Simple Churn Analytics Dashboard</h2>
            <p style="font-size: 16px; line-height: 1.6; color: #5f6368;">
                Упрощенный дашборд для анализа оттока пользователей. Содержит ключевые метрики и визуализации.
            </p>
            <div style="margin-top: 15px; padding: 10px; background: #e8f0fe; border-radius: 4px;">
                <strong>💡 Подсказка:</strong> Используйте фильтры для анализа конкретных сегментов пользователей.
            </div>
        </div>
        """
        
        # Get existing charts from user_churn_mart
        user_churn_mart = (
            db.session.query(Slice)
            .join(Slice.datasource)
            .filter(Slice.datasource_name == "user_churn_mart")
            .limit(8)
            .all()
        )
        
        # Get charts from model_comparison
        model_comparison = (
            db.session.query(Slice)
            .join(Slice.datasource)
            .filter(Slice.datasource_name == "model_comparison")
            .limit(2)
            .all()
        )
        
        # Get charts from segment_metrics
        segment_metrics = (
            db.session.query(Slice)
            .join(Slice.datasource)
            .filter(Slice.datasource_name == "segment_metrics")
            .limit(4)
            .all()
        )
        
        # Combine all charts
        all_charts = user_churn_mart + model_comparison + segment_metrics
        
        # Remove duplicates
        unique_charts = []
        chart_ids = set()
        for chart in all_charts:
            if chart.id not in chart_ids:
                unique_charts.append(chart)
                chart_ids.add(chart.id)
        
        # Limit to 12 charts to avoid overload
        dashboard_charts = unique_charts[:12]
        
        dashboard.slices = dashboard_charts
        
        # Simple layout
        position_json = {
            "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
            "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": []},
            "DASHBOARD_VERSION_KEY": "v2"
        }
        
        # Add charts in rows of 2
        for i in range(0, len(dashboard_charts), 2):
            row_id = f"ROW_{i}"
            position_json["GRID_ID"]["children"].append(row_id)
            position_json[row_id] = {
                "type": "ROW",
                "id": row_id,
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            }
            
            for j in range(2):
                if i + j < len(dashboard_charts):
                    chart = dashboard_charts[i + j]
                    col_id = f"COL_{i}_{j}"
                    chart_id = f"CHART_{chart.id}"
                    
                    position_json[row_id]["children"].append(col_id)
                    position_json[col_id] = {
                        "type": "COLUMN",
                        "id": col_id,
                        "children": [chart_id],
                        "parents": ["ROOT_ID", "GRID_ID", row_id],
                        "meta": {
                            "background": "BACKGROUND_TRANSPARENT",
                            "width": 6
                        }
                    }
                    position_json[chart_id] = {
                        "type": "CHART",
                        "id": chart_id,
                        "children": [],
                        "parents": ["ROOT_ID", "GRID_ID", row_id, col_id],
                        "meta": {
                            "chartId": chart.id,
                            "height": 40,
                            "sliceName": chart.slice_name,
                            "width": 12,
                            "uuid": str(chart.uuid)
                        }
                    }
        
        dashboard.position_json = json.dumps(position_json, ensure_ascii=False)
        
        # Simple metadata
        dashboard.json_metadata = json.dumps({
            "label_colors": {
                "high": "#ea4335",
                "medium": "#fbbc04",
                "low": "#34a853"
            },
            "refresh_frequency": 0,
            "expanded_slices": {},
            "timed_refresh_immune_slices": []
        }, ensure_ascii=False)
        
        db.session.commit()
        
        print("✅ Simple dashboard created successfully!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"URL: /superset/dashboard/vkr-churn-simple-dashboard/")
        print(f"Charts: {len(dashboard_charts)}")
        print("\n📋 Dashboard contains:")
        print("- User churn metrics (KPI cards)")
        print("- Model performance comparison")
        print("- Segment analysis")
        print("- Basic visualizations without complex JS")


if __name__ == "__main__":
    main()