import json
from pathlib import Path

from superset.app import create_app


def main():
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.models.dashboard import Dashboard
        
        print("🔧 Cleaning up problematic dashboards...")
        
        # Find and delete problematic dashboards
        problematic_dashboards = [
            "vkr-churn-production-dashboard",
            "vkr-churn-builder-dashboard"
        ]
        
        for slug in problematic_dashboards:
            dashboard = (
                db.session.query(Dashboard)
                .filter(Dashboard.slug == slug)
                .one_or_none()
            )
            if dashboard:
                print(f"🗑️  Deleting dashboard: {dashboard.dashboard_title}")
                db.session.delete(dashboard)
        
        # Create a new clean dashboard
        dashboard = Dashboard(
            dashboard_title="📊 Clean Churn Analytics Dashboard",
            slug="clean-churn-dashboard",
        )
        db.session.add(dashboard)
        
        dashboard.uuid = str(uuid.uuid4())
        dashboard.published = True
        dashboard.description = """
        <div style="padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 12px; margin-bottom: 25px; color: white;">
            <h1 style="font-size: 28px; margin-bottom: 10px;">📊 Clean Churn Analytics Dashboard</h1>
            <p style="font-size: 16px; opacity: 0.9;">
                Чистый дашборд для анализа оттока без сложных визуализаций.
            </p>
        </div>
        
        <div style="background: #f8f9fa; padding: 20px; border-radius: 8px; margin-bottom: 20px;">
            <h3 style="color: #1a73e8; margin-top: 0;">📋 Инструкция по использованию</h3>
            <ol style="color: #5f6368; line-height: 1.6;">
                <li>Выберите базу данных "VKR Churn Marketing Mart"</li>
                <li>Выберите таблицу для анализа (например, user_churn_mart)</li>
                <li>Создайте визуализацию используя простые типы: Table, Bar Chart, Pie Chart</li>
                <li>Добавьте созданные чарты на дашборд</li>
            </ol>
        </div>
        """
        
        # Empty dashboard - user will add charts manually
        dashboard.slices = []
        
        # Very simple layout
        dashboard.position_json = json.dumps({
            "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
            "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": ["TABS_ID"]},
            "TABS_ID": {
                "type": "TABS",
                "id": "TABS_ID",
                "children": ["TAB_1", "TAB_2"],
                "parents": ["ROOT_ID", "GRID_ID"],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "tabs": [
                        {"text": "Обзор", "id": "TAB_1"},
                        {"text": "Анализ", "id": "TAB_2"}
                    ]
                }
            },
            "TAB_1": {
                "type": "TAB",
                "id": "TAB_1",
                "children": ["TAB_1_GRID"],
                "parents": ["ROOT_ID", "GRID_ID", "TABS_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "TAB_1_GRID": {
                "type": "GRID",
                "id": "TAB_1_GRID",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "TABS_ID", "TAB_1"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "TAB_2": {
                "type": "TAB",
                "id": "TAB_2",
                "children": ["TAB_2_GRID"],
                "parents": ["ROOT_ID", "GRID_ID", "TABS_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "TAB_2_GRID": {
                "type": "GRID",
                "id": "TAB_2_GRID",
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", "TABS_ID", "TAB_2"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "DASHBOARD_VERSION_KEY": "v2"
        }, ensure_ascii=False)
        
        # Simple metadata without complex configurations
        dashboard.json_metadata = json.dumps({
            "refresh_frequency": 0,
            "expanded_slices": {},
            "timed_refresh_immune_slices": [],
            "default_filters": {}
        }, ensure_ascii=False)
        
        db.session.commit()
        
        print("✅ Clean dashboard created successfully!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"URL: /superset/dashboard/clean-churn-dashboard/")
        print("\n📋 Dashboard is ready for manual chart creation.")
        print("💡 Use simple chart types to avoid JavaScript errors.")


if __name__ == "__main__":
    import uuid
    main()