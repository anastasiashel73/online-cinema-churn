import json
import uuid
from pathlib import Path

from superset.app import create_app


def main():
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.models.dashboard import Dashboard
        
        # Create a simple dashboard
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
                Упрощенный дашборд для анализа оттока пользователей. Без сложных визуализаций.
            </p>
        </div>
        """
        
        # Empty dashboard for now - user can add charts manually
        dashboard.slices = []
        
        # Simple layout
        dashboard.position_json = json.dumps({
            "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
            "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": []},
            "DASHBOARD_VERSION_KEY": "v2"
        }, ensure_ascii=False)
        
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
        
        print("✅ Simple empty dashboard created successfully!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"URL: /superset/dashboard/vkr-churn-simple-dashboard/")
        print("\n📋 Dashboard is empty and ready for manual chart creation.")


if __name__ == "__main__":
    main()