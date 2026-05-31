import json
import sqlite3
import uuid
from pathlib import Path

from superset.app import create_app

superset_db = None
SqlaTable = None
TableColumn = None
SqlMetric = None
Database = None
Dashboard = None
Slice = None


BASE_DIR = Path(__file__).resolve().parent
MART_DB = BASE_DIR / "generated" / "superset" / "churn_marketing_dashboard.sqlite"
SQLALCHEMY_URI = f"sqlite:///{MART_DB}"

DATASET_NAMES = [
    "user_churn_mart",
    "segment_metrics", 
    "model_comparison",
    "recommendation_performance",
    "content_performance",
    "behavior_insights",
    "retention_playbook",
    "dashboard_risk_monthly",
    "dashboard_risk_segment_summary",
    "dashboard_high_risk_features",
    "dashboard_recommendation_monthly",
    "dashboard_recommendation_type_summary",
    "dashboard_genre_recommendation_summary",
    "dashboard_retention_playbook_full",
]


def sqlite_columns(table_name: str) -> list[tuple[str, str]]:
    with sqlite3.connect(MART_DB) as conn:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return [(row[1], row[2] or "TEXT") for row in rows]


def is_datetime_column(column_name: str) -> bool:
    lowered = column_name.lower()
    return lowered.endswith("_date") or lowered in {"date", "created_at", "updated_at"}


def metric(metric_name: str, expression: str) -> dict:
    return {"label": metric_name, "expressionType": "SQL", "sqlExpression": expression}


def datasource_ref(table: SqlaTable) -> str:
    return f"{table.id}__table"


def upsert_database() -> Database:
    database = (
        superset_db.session.query(Database)
        .filter(Database.database_name == "VKR Churn Marketing Mart")
        .one_or_none()
    )
    if database is None:
        database = Database(database_name="VKR Churn Marketing Mart")
        superset_db.session.add(database)

    database.sqlalchemy_uri = SQLALCHEMY_URI
    database.expose_in_sqllab = True
    database.allow_dml = False
    database.allow_ctas = False
    database.allow_cvas = False
    database.configuration_method = "sqlalchemy_form"
    database.extra = json.dumps(
        {
            "metadata_params": {},
            "engine_params": {},
            "schemas_allowed_for_csv_upload": [],
        }
    )
    return database


def upsert_dataset(database: Database, table_name: str) -> SqlaTable:
    # Use existing dataset if available
    dataset = (
        superset_db.session.query(SqlaTable)
        .filter(SqlaTable.database == database, SqlaTable.table_name == table_name)
        .one_or_none()
    )
    if dataset is None:
        dataset = SqlaTable(table_name=table_name, database=database)
        superset_db.session.add(dataset)

    dataset.schema = None
    dataset.main_dttm_col = None
    dataset.is_sqllab_view = False
    dataset.description = f"Продуктовая витрина для прогнозирования оттока: {table_name}"

    # Only update columns if dataset is newly created
    if dataset.id is None:
        existing_columns = {column.column_name: column for column in dataset.columns}
        for column_name, column_type in sqlite_columns(table_name):
            column = existing_columns.get(column_name)
            if column is None:
                column = TableColumn(column_name=column_name, table=dataset)
                superset_db.session.add(column)
            column.type = column_type
            column.is_dttm = is_datetime_column(column_name)
            column.groupby = True
            column.filterable = True
            column.is_active = True

        if not any(item.metric_name == "count" for item in dataset.metrics):
            superset_db.session.add(
                SqlMetric(
                    metric_name="count",
                    verbose_name="Количество записей",
                    expression="COUNT(*)",
                    table=dataset,
                )
            )

    return dataset


def chart_params(dataset: SqlaTable, viz_type: str, params: dict) -> str:
    payload = {
        "datasource": datasource_ref(dataset),
        "viz_type": viz_type,
        "row_limit": 1000,
        "adhoc_filters": [],
        "time_range": "No filter",
        **params,
    }
    return json.dumps(payload, ensure_ascii=False)


def upsert_chart(name: str, dataset: SqlaTable, viz_type: str, params: dict) -> Slice:
    chart = superset_db.session.query(Slice).filter(Slice.slice_name == name).one_or_none()
    if chart is None:
        chart = Slice(slice_name=name)
        superset_db.session.add(chart)

    chart.datasource_id = dataset.id
    chart.datasource_type = "table"
    chart.datasource_name = dataset.table_name
    chart.viz_type = viz_type
    chart.params = chart_params(dataset, viz_type, params)
    chart.description = "Продуктовая аналитика для удержания пользователей"
    return chart


def build_position_json(charts: list[Slice]) -> str:
    children = []
    metadata = {
        "CHART-ROOT": {"type": "ROOT", "id": "CHART-ROOT", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": children},
    }

    # Разделяем чарты по секциям
    header_charts = charts[:3]  # KPI карточки
    business_charts = charts[3:8]  # Бизнес-метрики
    model_charts = charts[8:12]  # Модельные метрики
    recommendation_charts = charts[12:17]  # Рекомендации
    retention_charts = charts[17:]  # Retention playbook

    # Header section - KPI cards
    header_id = "HEADER-SECTION"
    children.append(header_id)
    metadata[header_id] = {
        "type": "ROW",
        "id": header_id,
        "children": [f"KPI-{i}" for i in range(len(header_charts))],
        "parents": ["CHART-ROOT", "GRID_ID"],
        "meta": {"background": "BACKGROUND_TRANSPARENT", "height": 120},
    }

    for i, chart in enumerate(header_charts):
        chart_id = f"CHART-{chart.id}"
        metadata[f"KPI-{i}"] = {
            "type": "COLUMN",
            "id": f"KPI-{i}",
            "children": [chart_id],
            "parents": ["CHART-ROOT", "GRID_ID", header_id],
            "meta": {
                "background": "BACKGROUND_TRANSPARENT",
                "width": 4,  # 3 KPI cards in a row
            },
        }
        metadata[chart_id] = {
            "type": "CHART",
            "id": chart_id,
            "children": [],
            "parents": ["CHART-ROOT", "GRID_ID", header_id, f"KPI-{i}"],
            "meta": {
                "chartId": chart.id,
                "height": 100,
                "sliceName": chart.slice_name,
                "width": 12,
                "uuid": str(chart.uuid),
            },
        }

    # Business metrics section
    business_id = "BUSINESS-SECTION"
    children.append(business_id)
    metadata[business_id] = {
        "type": "ROW",
        "id": business_id,
        "children": [f"BIZ-{i}" for i in range(0, len(business_charts), 2)],
        "parents": ["CHART-ROOT", "GRID_ID"],
        "meta": {"background": "#F8F9FA", "height": 400},
    }

    for i in range(0, len(business_charts), 2):
        row_id = f"BIZ-{i}"
        row_charts = business_charts[i:i+2]
        column_ids = []
        
        for j, chart in enumerate(row_charts):
            chart_id = f"CHART-{chart.id}"
            column_id = f"BIZ-COL-{i}-{j}"
            column_ids.append(column_id)
            metadata[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [chart_id],
                "parents": ["CHART-ROOT", "GRID_ID", business_id, row_id],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "width": 6,
                },
            }
            metadata[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["CHART-ROOT", "GRID_ID", business_id, row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": 380,
                    "sliceName": chart.slice_name,
                    "width": 12,
                    "uuid": str(chart.uuid),
                },
            }
        
        metadata[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": column_ids,
            "parents": ["CHART-ROOT", "GRID_ID", business_id],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }

    # Model metrics section
    model_id = "MODEL-SECTION"
    children.append(model_id)
    metadata[model_id] = {
        "type": "ROW",
        "id": model_id,
        "children": [f"MODEL-{i}" for i in range(0, len(model_charts), 2)],
        "parents": ["CHART-ROOT", "GRID_ID"],
        "meta": {"background": "#E3F2FD", "height": 400},
    }

    for i in range(0, len(model_charts), 2):
        row_id = f"MODEL-{i}"
        row_charts = model_charts[i:i+2]
        column_ids = []
        
        for j, chart in enumerate(row_charts):
            chart_id = f"CHART-{chart.id}"
            column_id = f"MODEL-COL-{i}-{j}"
            column_ids.append(column_id)
            metadata[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [chart_id],
                "parents": ["CHART-ROOT", "GRID_ID", model_id, row_id],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "width": 6,
                },
            }
            metadata[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["CHART-ROOT", "GRID_ID", model_id, row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": 380,
                    "sliceName": chart.slice_name,
                    "width": 12,
                    "uuid": str(chart.uuid),
                },
            }
        
        metadata[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": column_ids,
            "parents": ["CHART-ROOT", "GRID_ID", model_id],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }

    # Recommendations section
    rec_id = "REC-SECTION"
    children.append(rec_id)
    metadata[rec_id] = {
        "type": "ROW",
        "id": rec_id,
        "children": [f"REC-{i}" for i in range(0, len(recommendation_charts), 2)],
        "parents": ["CHART-ROOT", "GRID_ID"],
        "meta": {"background": "#F3E5F5", "height": 400},
    }

    for i in range(0, len(recommendation_charts), 2):
        row_id = f"REC-{i}"
        row_charts = recommendation_charts[i:i+2]
        column_ids = []
        
        for j, chart in enumerate(row_charts):
            chart_id = f"CHART-{chart.id}"
            column_id = f"REC-COL-{i}-{j}"
            column_ids.append(column_id)
            metadata[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [chart_id],
                "parents": ["CHART-ROOT", "GRID_ID", rec_id, row_id],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "width": 6,
                },
            }
            metadata[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["CHART-ROOT", "GRID_ID", rec_id, row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": 380,
                    "sliceName": chart.slice_name,
                    "width": 12,
                    "uuid": str(chart.uuid),
                },
            }
        
        metadata[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": column_ids,
            "parents": ["CHART-ROOT", "GRID_ID", rec_id],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }

    # Retention playbook section
    retention_id = "RETENTION-SECTION"
    children.append(retention_id)
    metadata[retention_id] = {
        "type": "ROW",
        "id": retention_id,
        "children": ["RETENTION-COL"],
        "parents": ["CHART-ROOT", "GRID_ID"],
        "meta": {"background": "#E8F5E9", "height": 500},
    }

    retention_chart = retention_charts[0] if retention_charts else None
    if retention_chart:
        chart_id = f"CHART-{retention_chart.id}"
        metadata["RETENTION-COL"] = {
            "type": "COLUMN",
            "id": "RETENTION-COL",
            "children": [chart_id],
            "parents": ["CHART-ROOT", "GRID_ID", retention_id],
            "meta": {
                "background": "BACKGROUND_TRANSPARENT",
                "width": 12,
            },
        }
        metadata[chart_id] = {
            "type": "CHART",
            "id": chart_id,
            "children": [],
            "parents": ["CHART-ROOT", "GRID_ID", retention_id, "RETENTION-COL"],
            "meta": {
                "chartId": retention_chart.id,
                "height": 480,
                "sliceName": retention_chart.slice_name,
                "width": 12,
                "uuid": str(retention_chart.uuid),
            },
        }

    metadata["DASHBOARD_VERSION_KEY"] = "v2"
    return json.dumps(metadata, ensure_ascii=False)


def main() -> None:
    global superset_db, SqlaTable, TableColumn, SqlMetric, Database, Dashboard, Slice

    app = create_app()
    with app.app_context():
        from superset import db as initialized_db
        from superset.connectors.sqla.models import SqlaTable as InitializedSqlaTable
        from superset.connectors.sqla.models import SqlMetric as InitializedSqlMetric
        from superset.connectors.sqla.models import TableColumn as InitializedTableColumn
        from superset.models.core import Database as InitializedDatabase
        from superset.models.dashboard import Dashboard as InitializedDashboard
        from superset.models.slice import Slice as InitializedSlice

        superset_db = initialized_db
        SqlaTable = InitializedSqlaTable
        TableColumn = InitializedTableColumn
        SqlMetric = InitializedSqlMetric
        Database = InitializedDatabase
        Dashboard = InitializedDashboard
        Slice = InitializedSlice

        database = upsert_database()
        superset_db.session.flush()

        datasets = {
            table_name: upsert_dataset(database, table_name)
            for table_name in DATASET_NAMES
        }
        superset_db.session.flush()

        # Header KPI Cards
        charts = [
            # KPI Cards
            upsert_chart(
                "🚀 KPI: Активные пользователи",
                datasets["user_churn_mart"],
                "big_number_total",
                {
                    "metric": metric("Пользователи", "COUNT(*)"),
                    "header_font_size": 24,
                    "subheader_font_size": 14,
                    "color_picker": {
                        "name": "blue",
                        "hex": "#1A73E8",
                    },
                    "y_axis_format": ",.0f",
                },
            ),
            upsert_chart(
                "📈 KPI: Выручка под риском",
                datasets["user_churn_mart"],
                "big_number_total",
                {
                    "metric": metric("Revenue at risk", "SUM(revenue_at_risk)"),
                    "header_font_size": 24,
                    "subheader_font_size": 14,
                    "color_picker": {
                        "name": "red",
                        "hex": "#EA4335",
                    },
                    "y_axis_format": "$,.0f",
                },
            ),
            upsert_chart(
                "⚠️ KPI: Пользователи высокого риска",
                datasets["user_churn_mart"],
                "big_number_total",
                {
                    "metric": metric(
                        "High+ risk users",
                        "SUM(CASE WHEN risk_band IN ('high', 'critical') THEN 1 ELSE 0 END)",
                    ),
                    "header_font_size": 24,
                    "subheader_font_size": 14,
                    "color_picker": {
                        "name": "orange",
                        "hex": "#FBBC04",
                    },
                    "y_axis_format": ",.0f",
                },
            ),
            
            # Business Metrics
            upsert_chart(
                "💰 Выручка под риском по тарифам",
                datasets["segment_metrics"],
                "dist_bar",
                {
                    "groupby": ["segment_value"],
                    "metric": metric("Revenue at risk", "SUM(revenue_at_risk)"),
                    "adhoc_filters": [
                        {
                            "clause": "WHERE",
                            "expressionType": "SIMPLE",
                            "subject": "segment_type",
                            "operator": "==",
                            "comparator": "subscription_plan",
                            "filterOptionName": "filter_2",
                        }
                    ],
                    "color_picker": {
                        "name": "green",
                        "hex": "#34A853",
                    },
                    "y_axis_format": "$,.0f",
                    "show_legend": True,
                },
            ),
            upsert_chart(
                "📊 Уровень оттока по сегментам",
                datasets["segment_metrics"],
                "heatmap",
                {
                    "groupby": ["segment_type", "segment_value"],
                    "metric": metric("Churn Rate", "AVG(actual_churn_rate)"),
                    "color_scheme": "heatmap_colors",
                    "normalize_across": "heatmap",
                    "y_axis_format": ".1%",
                },
            ),
            upsert_chart(
                "🎯 Факторы оттока по важности",
                datasets["dashboard_high_risk_features"],
                "bar",
                {
                    "groupby": ["feature_label"],
                    "metric": metric("Delta", "AVG(abs_delta)"),
                    "order_bars": True,
                    "color_picker": {
                        "name": "purple",
                        "hex": "#9C27B0",
                    },
                    "y_axis_format": ".3f",
                },
            ),
            upsert_chart(
                "📱 Доля пользователей по устройствам",
                datasets["segment_metrics"],
                "pie",
                {
                    "groupby": ["segment_value"],
                    "metric": metric("Users", "SUM(users)"),
                    "adhoc_filters": [
                        {
                            "clause": "WHERE",
                            "expressionType": "SIMPLE",
                            "subject": "segment_type",
                            "operator": "==",
                            "comparator": "primary_device",
                            "filterOptionName": "filter_1",
                        }
                    ],
                    "pie_label_type": "key",
                    "donut": True,
                    "color_scheme": "bnbColors",
                },
            ),
            upsert_chart(
                "🌍 География риска",
                datasets["user_churn_mart"],
                "world_map",
                {
                    "entity": "country",
                    "metric": metric("Avg Risk Score", "AVG(business_risk_score)"),
                    "select_country": "country",
                    "color_scheme": "blue_white_yellow",
                },
            ),
            
            # Model Metrics
            upsert_chart(
                "🤖 Сравнение моделей ML",
                datasets["model_comparison"],
                "table",
                {
                    "all_columns": [
                        "model_name",
                        "auc",
                        "ap", 
                        "f1",
                        "accuracy",
                        "model_family",
                    ],
                    "order_by_cols": [{"column": "auc", "direction": "desc"}],
                    "row_limit": 10,
                    "color_pns": True,
                },
            ),
            upsert_chart(
                "📊 AUC моделей по семействам",
                datasets["model_comparison"],
                "box_plot",
                {
                    "groupby": ["model_family"],
                    "metric": metric("AUC", "auc"),
                    "color_scheme": "googleColors",
                },
            ),
            upsert_chart(
                "📈 Динамика среднего риска по месяцам",
                datasets["dashboard_risk_monthly"],
                "echarts_timeseries_line",
                {
                    "granularity_sqla": "month",
                    "time_grain_sqla": "P1M",
                    "metrics": [
                        metric("Avg Risk Score", "AVG(avg_risk_score)"),
                        metric("High Risk Users", "SUM(CASE WHEN avg_risk_score > 0.5 THEN 1 ELSE 0 END)"),
                    ],
                    "groupby": [],
                    "row_limit": 100,
                    "color_scheme": "d3Category10",
                },
            ),
            upsert_chart(
                "🎯 Распределение пользователей по риск-сегментам",
                datasets["dashboard_risk_segment_summary"],
                "pie",
                {
                    "groupby": ["risk_band"],
                    "metric": metric("Users", "SUM(users)"),
                    "pie_label_type": "key_percent",
                    "donut": True,
                    "color_scheme": "fire",
                },
            ),
            
            # Recommendation Performance
            upsert_chart(
                "🎬 CTR рекомендаций по жанрам",
                datasets["dashboard_genre_recommendation_summary"],
                "treemap",
                {
                    "groupby": ["genre_primary", "risk_band"],
                    "metric": metric("CTR", "AVG(ctr)"),
                    "color_scheme": "googleColors",
                    "number_format": ".1%",
                },
            ),
            upsert_chart(
                "📊 Эффективность рекомендаций по типам",
                datasets["dashboard_recommendation_type_summary"],
                "bar",
                {
                    "groupby": ["recommendation_type", "risk_band"],
                    "metrics": [
                        metric("CTR", "AVG(ctr)"),
                        metric("Churn Rate", "AVG(exposed_churn_rate)"),
                    ],
                    "color_scheme": "d3Category10",
                    "bar_stacked": True,
                    "y_axis_format": ".1%",
                },
            ),
            upsert_chart(
                "📈 Динамика CTR по месяцам",
                datasets["dashboard_recommendation_monthly"],
                "echarts_timeseries_line",
                {
                    "granularity_sqla": "month",
                    "time_grain_sqla": "P1M",
                    "metrics": [
                        metric("CTR", "AVG(ctr)"),
                        metric("Clicks", "SUM(clicks)"),
                    ],
                    "groupby": [],
                    "row_limit": 100,
                    "color_scheme": "d3Category20",
                    "y_axis_format": ".1%",
                },
            ),
            upsert_chart(
                "🎯 Конверсия по типам рекомендаций",
                datasets["dashboard_recommendation_type_summary"],
                "pie",
                {
                    "groupby": ["recommendation_type"],
                    "metric": metric("Recommendations", "SUM(recommendations)"),
                    "pie_label_type": "key",
                    "donut": True,
                    "color_scheme": "bnbColors",
                },
            ),
            upsert_chart(
                "📊 Рекомендации: CTR vs Отток",
                datasets["dashboard_recommendation_type_summary"],
                "scatter",
                {
                    "x_axis": "ctr",
                    "y_axis": "exposed_churn_rate",
                    "groupby": ["recommendation_type"],
                    "series": "recommendation_type",
                    "size": "recommendations",
                    "color_scheme": "d3Category10",
                    "x_axis_format": ".1%",
                    "y_axis_format": ".1%",
                },
            ),
            
            # Retention Playbook
            upsert_chart(
                "🎯 Retention Playbook: сценарии удержания",
                datasets["dashboard_retention_playbook_full"],
                "table_pivot",
                {
                    "groupby": [
                        "segment_condition",
                        "risk_driver",
                        "recommended_campaign",
                        "channel",
                        "metric_to_monitor",
                        "success_kpi",
                        "users",
                        "revenue_at_risk",
                    ],
                    "metrics": [],
                    "pivot_columns": [],
                    "row_limit": 20,
                    "include_search": True,
                    "color_pns": True,
                    "conditional_formatting": [
                        {
                            "column": "revenue_at_risk",
                            "operator": ">",
                            "value": 1000,
                            "color": "red",
                            "scheme": "NUMBER",
                        },
                        {
                            "column": "users",
                            "operator": ">",
                            "value": 500,
                            "color": "orange",
                            "scheme": "NUMBER",
                        }
                    ],
                },
            ),
        ]
        superset_db.session.flush()

        dashboard = (
            superset_db.session.query(Dashboard)
            .filter(Dashboard.dashboard_title == "🚀 Продуктовая аналитика оттока: ML Insights & Business Impact")
            .one_or_none()
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="🚀 Продуктовая аналитика оттока: ML Insights & Business Impact",
                slug="vkr-churn-production-dashboard",
            )
            superset_db.session.add(dashboard)

        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.published = True
        dashboard.description = (
            "Продуктовый дашборд для маркетинга и продукта: анализ оттока, эффективность ML-моделей, "
            "рекомендации и сценарии удержания. Фокус на бизнес-выводах и ROI от ML-решений."
        )
        dashboard.slices = charts
        dashboard.position_json = build_position_json(charts)
        dashboard.json_metadata = json.dumps(
            {
                "label_colors": {},
                "timed_refresh_immune_slices": [],
                "expanded_slices": {},
                "refresh_frequency": 3600,  # 1 hour
                "default_filters": {
                    "country": ["USA", "Canada"],
                    "risk_band": ["high", "critical"],
                },
            },
            ensure_ascii=False,
        )

        superset_db.session.commit()

        print("Production dashboard is ready!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"URL: /superset/dashboard/vkr-churn-production-dashboard/")
        print(f"Charts: {len(charts)} interactive visualizations")
        print(f"Datasets: {len(DATASET_NAMES)} data marts")


if __name__ == "__main__":
    main()