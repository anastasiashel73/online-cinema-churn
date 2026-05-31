import json
import sqlite3
import uuid
from pathlib import Path

from superset.app import create_app

superset_db = None
SqlaTable = None
Slice = None


BASE_DIR = Path(__file__).resolve().parent
MART_DB = BASE_DIR / "generated" / "superset" / "churn_marketing_dashboard.sqlite"


def chart_params(dataset_id: int, viz_type: str, params: dict) -> str:
    payload = {
        "datasource": f"{dataset_id}__table",
        "viz_type": viz_type,
        "row_limit": 1000,
        "adhoc_filters": [],
        "time_range": "No filter",
        **params,
    }
    return json.dumps(payload, ensure_ascii=False)


def upsert_chart(name: str, dataset_id: int, viz_type: str, params: dict) -> Slice:
    chart = superset_db.session.query(Slice).filter(Slice.slice_name == name).one_or_none()
    if chart is None:
        chart = Slice(slice_name=name)
        superset_db.session.add(chart)

    chart.datasource_id = dataset_id
    chart.datasource_type = "table"
    chart.datasource_name = f"table_{dataset_id}"
    chart.viz_type = viz_type
    chart.params = chart_params(dataset_id, viz_type, params)
    chart.description = "Бизнес-аналитика для принятия решений"
    return chart


def main():
    global superset_db, Slice
    
    app = create_app()
    with app.app_context():
        from superset import db as initialized_db
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice as InitializedSlice
        
        superset_db = initialized_db
        Slice = InitializedSlice
        
        # Get the dashboard
        dashboard = (
            superset_db.session.query(Dashboard)
            .filter(Dashboard.slug == "vkr-churn-production-dashboard")
            .one_or_none()
        )
        
        if not dashboard:
            print("Dashboard not found!")
            return
            
        # Get existing charts
        existing_charts = list(dashboard.slices)
        
        # Create business insights charts
        business_insights = [
            # ROI Chart
            upsert_chart(
                "💰 ROI ML-модели: экономия на удержании",
                1,  # user_churn_mart dataset ID
                "big_number_total",
                {
                    "metric": {
                        "label": "Потенциальная экономия",
                        "expressionType": "SQL",
                        "sqlExpression": "SUM(CASE WHEN risk_band IN ('high', 'critical') THEN revenue_at_risk * 0.3 ELSE 0 END)"
                    },
                    "header_font_size": 24,
                    "subheader_font_size": 14,
                    "color_picker": {
                        "name": "green",
                        "hex": "#34A853",
                    },
                    "y_axis_format": "$,.0f",
                },
            ),
            
            # Churn Drivers Heatmap
            upsert_chart(
                "🔥 Карта факторов оттока",
                1,  # user_churn_mart dataset ID
                "heatmap",
                {
                    "groupby": ["subscription_plan", "primary_risk_driver"],
                    "metric": {
                        "label": "Users",
                        "expressionType": "SQL",
                        "sqlExpression": "COUNT(*)"
                    },
                    "color_scheme": "fire",
                    "normalize_across": "heatmap",
                    "number_format": ",.0f",
                },
            ),
            
            # Retention Cost Analysis
            upsert_chart(
                "💸 Стоимость удержания vs Потери",
                1,  # user_churn_mart dataset ID
                "scatter",
                {
                    "x_axis": "monthly_spend",
                    "y_axis": "revenue_at_risk",
                    "groupby": ["risk_band"],
                    "series": "risk_band",
                    "size": "business_risk_score",
                    "color_scheme": "d3Category10",
                    "x_axis_format": "$,.0f",
                    "y_axis_format": "$,.0f",
                },
            ),
            
            # Monthly Trend with Business Events
            upsert_chart(
                "📈 Динамика оттока с бизнес-событиями",
                9,  # dashboard_risk_monthly dataset ID
                "echarts_timeseries_bar",
                {
                    "granularity_sqla": "month",
                    "time_grain_sqla": "P1M",
                    "metrics": [
                        {
                            "label": "High Risk Users",
                            "expressionType": "SQL",
                            "sqlExpression": "SUM(CASE WHEN avg_risk_score > 0.5 THEN active_users ELSE 0 END)"
                        },
                        {
                            "label": "Revenue at Risk",
                            "expressionType": "SQL",
                            "sqlExpression": "revenue_at_risk"
                        }
                    ],
                    "groupby": [],
                    "row_limit": 100,
                    "color_scheme": "d3Category10",
                    "y_axis_format": ",.0f",
                    "annotation_layers": [
                        {
                            "name": "ML Model Launch",
                            "description": "Запуск прогнозной модели",
                            "value": "2025-12-01",
                            "overlayType": "line"
                        }
                    ]
                },
            ),
            
            # Recommendation Impact
            upsert_chart(
                "🎯 Влияние рекомендаций на отток",
                11,  # dashboard_recommendation_type_summary dataset ID
                "bubble",
                {
                    "x_axis": "ctr",
                    "y_axis": "exposed_churn_rate",
                    "size": "recommendations",
                    "groupby": ["recommendation_type"],
                    "color_scheme": "d3Category20",
                    "x_axis_format": ".1%",
                    "y_axis_format": ".1%",
                },
            ),
            
            # Device vs Genre Performance
            upsert_chart(
                "📱 Устройства vs Жанры: эффективность",
                1,  # user_churn_mart dataset ID
                "pivot_table",
                {
                    "groupby": ["primary_device"],
                    "metrics": [
                        {
                            "label": "Avg Completion Rate",
                            "expressionType": "SQL",
                            "sqlExpression": "AVG(completion_rate)"
                        },
                        {
                            "label": "Avg CTR",
                            "expressionType": "SQL",
                            "sqlExpression": "AVG(rec_ctr)"
                        }
                    ],
                    "columns": ["favorite_genre"],
                    "pandas_aggfunc": "mean",
                    "number_format": ".1%",
                    "color_pns": True,
                },
            ),
            
            # Business Summary Table
            upsert_chart(
                "📊 Бизнес-сводка по сегментам",
                2,  # segment_metrics dataset ID
                "table",
                {
                    "all_columns": [
                        "segment_type",
                        "segment_value", 
                        "users",
                        "actual_churn_rate",
                        "avg_risk_score",
                        "revenue_at_risk",
                        {
                            "label": "Priority Score",
                            "expressionType": "SQL",
                            "sqlExpression": "actual_churn_rate * revenue_at_risk / 1000"
                        }
                    ],
                    "order_by_cols": [
                        {"column": "Priority Score", "direction": "desc"}
                    ],
                    "row_limit": 15,
                    "include_search": True,
                    "conditional_formatting": [
                        {
                            "column": "Priority Score",
                            "operator": ">",
                            "value": 100,
                            "color": "red",
                            "scheme": "NUMBER"
                        },
                        {
                            "column": "actual_churn_rate",
                            "operator": ">",
                            "value": 0.25,
                            "color": "orange",
                            "scheme": "NUMBER"
                        }
                    ]
                },
            ),
            
            # Action Plan Timeline
            upsert_chart(
                "📅 План действий по удержанию",
                14,  # dashboard_retention_playbook_full dataset ID
                "table",
                {
                    "all_columns": [
                        "risk_driver",
                        "recommended_campaign",
                        "channel",
                        "metric_to_monitor",
                        "success_kpi",
                        "users",
                        "revenue_at_risk"
                    ],
                    "order_by_cols": [
                        {"column": "revenue_at_risk", "direction": "desc"}
                    ],
                    "row_limit": 10,
                    "include_search": True,
                    "color_pns": True,
                },
            )
        ]
        
        # Add new charts to dashboard
        all_charts = existing_charts + business_insights
        dashboard.slices = all_charts
        
        # Update dashboard position_json to include new charts
        # This is a simplified approach - in production you'd want to rebuild the layout properly
        dashboard.position_json = json.dumps({
            "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
            "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": ["CHART-SECTION"]},
            "CHART-SECTION": {
                "type": "ROW",
                "id": "CHART-SECTION",
                "children": [f"CHART-{chart.id}" for chart in all_charts],
                "parents": ["ROOT_ID", "GRID_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"}
            },
            "DASHBOARD_VERSION_KEY": "v2"
        }, ensure_ascii=False)
        
        superset_db.session.commit()
        
        print("Business insights added to dashboard!")
        print(f"Total charts: {len(all_charts)}")
        print("New charts:")
        print("- ROI ML-модели: экономия на удержании")
        print("- 🔥 Карта факторов оттока")
        print("- 💸 Стоимость удержания vs Потери")
        print("- 📈 Динамика оттока с бизнес-событиями")
        print("- 🎯 Влияние рекомендаций на отток")
        print("- 📱 Устройства vs Жанры: эффективность")
        print("- 📊 Бизнес-сводка по сегментам")
        print("- 📅 План действий по удержанию")


if __name__ == "__main__":
    main()