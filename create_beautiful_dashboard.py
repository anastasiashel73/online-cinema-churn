#!/usr/bin/env python3
"""
Beautiful Churn Analytics Dashboard
==================================

Creates a beautiful, functional dashboard for churn analytics with business insights.
Uses only simple visualizations to avoid JavaScript errors.

Chart types used:
- Big Number (KPI cards)
- Table 
- Pie Chart
- Bar Chart
- Dist Bar (grouped bar charts)
"""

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
    "dashboard_risk_segment_summary",
    "dashboard_high_risk_features",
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
    dataset.description = f"Churn analytics data mart: {table_name}"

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
                    verbose_name="Count",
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
    chart.description = "Churn analytics visualization"
    return chart


def build_position_json(charts: list[Slice]) -> str:
    children = []
    metadata = {
        "CHART-ROOT": {"type": "ROOT", "id": "CHART-ROOT", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": children},
    }

    # Header section - KPI cards (first 3 charts)
    header_charts = charts[:3]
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

    # Risk analysis section (next 3 charts)
    risk_charts = charts[3:6]
    risk_id = "RISK-SECTION"
    children.append(risk_id)
    metadata[risk_id] = {
        "type": "ROW",
        "id": risk_id,
        "children": [f"RISK-{i}" for i in range(0, len(risk_charts), 2)],
        "parents": ["CHART-ROOT", "GRID_ID"],
        "meta": {"background": "#F8F9FA", "height": 400},
    }

    for i in range(0, len(risk_charts), 2):
        row_id = f"RISK-{i}"
        row_charts = risk_charts[i:i+2]
        column_ids = []
        
        for j, chart in enumerate(row_charts):
            chart_id = f"CHART-{chart.id}"
            column_id = f"RISK-COL-{i}-{j}"
            column_ids.append(column_id)
            metadata[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [chart_id],
                "parents": ["CHART-ROOT", "GRID_ID", risk_id, row_id],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "width": 6,
                },
            }
            metadata[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["CHART-ROOT", "GRID_ID", risk_id, row_id, column_id],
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
            "parents": ["CHART-ROOT", "GRID_ID", risk_id],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }

    # Model performance section (next 2 charts)
    model_charts = charts[6:8]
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

    # Retention playbook section (last chart)
    retention_charts = charts[8:]
    retention_id = "RETENTION-SECTION"
    children.append(retention_id)
    metadata[retention_id] = {
        "type": "ROW",
        "id": retention_id,
        "children": ["RETENTION-COL"],
        "parents": ["CHART-ROOT", "GRID_ID"],
        "meta": {"background": "#E8F5E9", "height": 500},
    }

    if retention_charts:
        retention_chart = retention_charts[0]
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

        # Create 9 beautiful charts
        charts = [
            # KPI Cards (3 charts)
            upsert_chart(
                "🚀 Active Users",
                datasets["user_churn_mart"],
                "big_number_total",
                {
                    "metric": metric("Users", "COUNT(*)"),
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
                "💰 Revenue at Risk",
                datasets["user_churn_mart"],
                "big_number_total",
                {
                    "metric": metric("Revenue", "SUM(revenue_at_risk)"),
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
                "⚠️ High Risk Users",
                datasets["user_churn_mart"],
                "big_number_total",
                {
                    "metric": metric(
                        "High Risk",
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
            
            # Risk Analysis (3 charts)
            upsert_chart(
                "📊 Risk Distribution",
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
            upsert_chart(
                "💰 Revenue by Subscription",
                datasets["segment_metrics"],
                "dist_bar",
                {
                    "groupby": ["segment_value"],
                    "metric": metric("Revenue", "SUM(revenue_at_risk)"),
                    "adhoc_filters": [
                        {
                            "clause": "WHERE",
                            "expressionType": "SIMPLE",
                            "subject": "segment_type",
                            "operator": "==",
                            "comparator": "subscription_plan",
                            "filterOptionName": "filter_1",
                        }
                    ],
                    "color_picker": {
                        "name": "green",
                        "hex": "#34A853",
                    },
                    "y_axis_format": "$,.0f",
                },
            ),
            upsert_chart(
                "🎯 Top Risk Factors",
                datasets["dashboard_high_risk_features"],
                "bar",
                {
                    "groupby": ["feature_label"],
                    "metric": metric("Impact", "AVG(abs_delta)"),
                    "order_bars": True,
                    "color_picker": {
                        "name": "purple",
                        "hex": "#9C27B0",
                    },
                    "y_axis_format": ".3f",
                },
            ),
            
            # Model Performance (2 charts)
            upsert_chart(
                "🤖 Model Comparison",
                datasets["model_comparison"],
                "table",
                {
                    "all_columns": [
                        "model_name",
                        "auc",
                        "accuracy",
                        "model_family",
                    ],
                    "order_by_cols": [{"column": "auc", "direction": "desc"}],
                    "row_limit": 10,
                    "color_pns": True,
                },
            ),
            upsert_chart(
                "📱 Device Distribution",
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
                            "filterOptionName": "filter_2",
                        }
                    ],
                    "pie_label_type": "key",
                    "donut": True,
                    "color_scheme": "bnbColors",
                },
            ),
            
            # Retention Playbook (1 chart)
            upsert_chart(
                "🎯 Retention Playbook",
                datasets["dashboard_high_risk_features"],
                "table",
                {
                    "all_columns": [
                        "feature_label",
                        "abs_delta",
                        "risk_band",
                        "users_affected",
                    ],
                    "order_by_cols": [{"column": "abs_delta", "direction": "desc"}],
                    "row_limit": 15,
                    "color_pns": True,
                    "conditional_formatting": [
                        {
                            "column": "abs_delta",
                            "operator": ">",
                            "value": 0.1,
                            "color": "red",
                            "scheme": "NUMBER",
                        }
                    ],
                },
            ),
        ]
        superset_db.session.flush()

        dashboard = (
            superset_db.session.query(Dashboard)
            .filter(Dashboard.dashboard_title == "Beautiful Churn Analytics Dashboard")
            .one_or_none()
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="Beautiful Churn Analytics Dashboard",
                slug="beautiful-churn-dashboard",
            )
            superset_db.session.add(dashboard)

        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.published = True
        dashboard.description = (
            "A beautiful, functional dashboard for churn analytics with business insights. "
            "Focus on key metrics, risk analysis, and retention recommendations."
        )
        dashboard.slices = charts
        dashboard.position_json = build_position_json(charts)
        dashboard.json_metadata = json.dumps(
            {
                "label_colors": {},
                "timed_refresh_immune_slices": [],
                "expanded_slices": {},
                "refresh_frequency": 3600,
                "default_filters": {
                    "risk_band": ["high", "critical"],
                },
            },
            ensure_ascii=False,
        )

        superset_db.session.commit()

        print("Beautiful dashboard created successfully!")
        print(f"Dashboard: {dashboard.dashboard_title}")
        print(f"URL: /superset/dashboard/beautiful-churn-dashboard/")
        print(f"Charts: {len(charts)} visualizations")
        print(f"Datasets: {len(DATASET_NAMES)} data marts")


if __name__ == "__main__":
    main()