import json
import sqlite3
import uuid
from pathlib import Path

from superset.app import create_app


BASE_DIR = Path(__file__).resolve().parent
MART_DB = BASE_DIR / "generated" / "superset" / "churn_marketing_dashboard.sqlite"
SQLALCHEMY_URI = f"sqlite:///{MART_DB}"


TABLES = {
    "user_churn_mart": None,
    "dashboard_risk_segment_summary": None,
    "dashboard_high_risk_features": None,
    "dashboard_recommendation_type_summary": None,
    "dashboard_genre_recommendation_summary": None,
    "dashboard_retention_playbook_full": None,
    "content_performance": None,
}


def metric(label: str, expression: str) -> dict:
    return {"label": label, "expressionType": "SQL", "sqlExpression": expression}


def chart_params(dataset_id: int, viz_type: str, payload: dict) -> str:
    return json.dumps(
        {
            "datasource": f"{dataset_id}__table",
            "viz_type": viz_type,
            "time_range": "No filter",
            "adhoc_filters": [],
            "row_limit": 100,
            **payload,
        },
        ensure_ascii=False,
    )


def sqlite_columns(table_name: str) -> list[tuple[str, str]]:
    with sqlite3.connect(MART_DB) as conn:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return [(row[1], row[2] or "TEXT") for row in rows]


def layout(charts: list) -> str:
    grid_children = []
    result = {
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {
            "type": "GRID",
            "id": "GRID_ID",
            "children": grid_children,
            "parents": ["ROOT_ID"],
        },
        "DASHBOARD_VERSION_KEY": "v2",
    }

    for row_index in range(0, len(charts), 2):
        row_id = f"ROW-{row_index}"
        row_charts = charts[row_index : row_index + 2]
        column_ids = []
        grid_children.append(row_id)

        for column_index, chart in enumerate(row_charts):
            column_id = f"COLUMN-{row_index}-{column_index}"
            chart_id = f"CHART-{chart.id}"
            column_ids.append(column_id)
            result[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [chart_id],
                "parents": ["ROOT_ID", "GRID_ID", row_id],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "width": 6 if len(row_charts) == 2 else 12,
                },
            }
            result[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": 30 if chart.viz_type == "big_number_total" else 46,
                    "sliceName": chart.slice_name,
                    "uuid": str(chart.uuid),
                    "width": 12,
                },
            }

        result[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": column_ids,
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }
    return json.dumps(result, ensure_ascii=False)


def main() -> None:
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.connectors.sqla.models import SqlaTable, TableColumn
        from superset.models.core import Database
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice

        database = (
            db.session.query(Database)
            .filter(Database.database_name == "VKR Churn Marketing Mart")
            .one_or_none()
        )
        if database is None:
            database = Database(
                database_name="VKR Churn Marketing Mart",
                sqlalchemy_uri=SQLALCHEMY_URI,
                expose_in_sqllab=True,
                configuration_method="sqlalchemy_form",
            )
            db.session.add(database)
            db.session.flush()

        def dataset(table_name: str, dttm_col: str | None = None) -> SqlaTable:
            ds = (
                db.session.query(SqlaTable)
                .filter(SqlaTable.database_id == database.id, SqlaTable.table_name == table_name)
                .one_or_none()
            )
            if ds is None:
                ds = SqlaTable(table_name=table_name, database=database)
                db.session.add(ds)
            ds.main_dttm_col = dttm_col
            ds.description = f"Отчетная маркетинговая витрина ВКР: {table_name}"
            existing = {column.column_name: column for column in ds.columns}
            for column_name, column_type in sqlite_columns(table_name):
                column = existing.get(column_name)
                if column is None:
                    column = TableColumn(column_name=column_name, table=ds)
                    db.session.add(column)
                column.type = column_type
                column.is_dttm = column_name == dttm_col
                column.groupby = True
                column.filterable = True
                column.is_active = True
            return ds

        datasets = {name: dataset(name, dttm_col) for name, dttm_col in TABLES.items()}
        db.session.flush()

        def chart(name: str, table_name: str, viz_type: str, payload: dict) -> Slice:
            item = db.session.query(Slice).filter(Slice.slice_name == name).one_or_none()
            if item is None:
                item = Slice(slice_name=name)
                db.session.add(item)
            ds = datasets[table_name]
            item.datasource_id = ds.id
            item.datasource_type = "table"
            item.datasource_name = ds.table_name
            item.viz_type = viz_type
            item.params = chart_params(ds.id, viz_type, payload)
            return item

        charts = [
            chart(
                "REPORT KPI: аудитория кампаний",
                "user_churn_mart",
                "big_number_total",
                {
                    "metric": metric(
                        "Пользователи high+critical",
                        "SUM(CASE WHEN risk_band IN ('high', 'critical') THEN 1 ELSE 0 END)",
                    )
                },
            ),
            chart(
                "REPORT KPI: потенциально сохраняемая выручка",
                "user_churn_mart",
                "big_number_total",
                {"metric": metric("Revenue at risk", "SUM(revenue_at_risk)")},
            ),
            chart(
                "REPORT VIS: аудитория по драйверам риска",
                "dashboard_retention_playbook_full",
                "pie",
                {
                    "groupby": ["risk_driver"],
                    "metric": metric("Пользователи", "SUM(users)"),
                    "donut": True,
                    "show_labels": True,
                    "row_limit": 10,
                },
            ),
            chart(
                "REPORT VIS: выручка под риском по драйверам",
                "dashboard_retention_playbook_full",
                "pie",
                {
                    "groupby": ["risk_driver"],
                    "metric": metric("Revenue at risk", "SUM(revenue_at_risk)"),
                    "donut": True,
                    "show_labels": True,
                    "row_limit": 10,
                },
            ),
            chart(
                "REPORT: аудитория удержания по драйверам риска",
                "dashboard_retention_playbook_full",
                "table",
                {
                    "all_columns": [
                        "risk_driver",
                        "users",
                        "revenue_at_risk",
                        "recommended_campaign",
                        "channel",
                        "success_kpi",
                    ],
                    "order_by_cols": [],
                    "row_limit": 10,
                },
            ),
            chart(
                "REPORT VIS: клики по типам рекомендаций",
                "dashboard_recommendation_type_summary",
                "pie",
                {
                    "groupby": ["recommendation_type"],
                    "metric": metric("Клики", "SUM(clicks)"),
                    "donut": True,
                    "show_labels": True,
                    "row_limit": 10,
                },
            ),
            chart(
                "REPORT VIS: жанры для реактивации",
                "dashboard_genre_recommendation_summary",
                "pie",
                {
                    "groupby": ["genre_primary"],
                    "metric": metric("Клики", "SUM(clicks)"),
                    "donut": True,
                    "show_labels": True,
                    "row_limit": 8,
                },
            ),
            chart(
                "REPORT: топ факторов высокого риска",
                "dashboard_high_risk_features",
                "table",
                {
                    "all_columns": [
                        "feature_label",
                        "high_risk_mean",
                        "low_medium_risk_mean",
                        "delta_high_minus_other",
                        "interpretation",
                    ],
                    "order_by_cols": [],
                    "row_limit": 10,
                },
            ),
            chart(
                "REPORT: рекомендации с лучшей конверсией",
                "dashboard_recommendation_type_summary",
                "table",
                {
                    "all_columns": [
                        "recommendation_type",
                        "risk_band",
                        "recommendations",
                        "clicks",
                        "ctr",
                        "exposed_churn_rate",
                    ],
                    "order_by_cols": [],
                    "row_limit": 20,
                },
            ),
            chart(
                "REPORT: жанры для реактивации",
                "dashboard_genre_recommendation_summary",
                "table",
                {
                    "all_columns": [
                        "genre_primary",
                        "risk_band",
                        "recommendations",
                        "clicks",
                        "ctr",
                        "exposed_churn_rate",
                    ],
                    "order_by_cols": [],
                    "row_limit": 25,
                },
            ),
            chart(
                "REPORT: контентная вовлеченность по жанрам",
                "content_performance",
                "table",
                {
                    "all_columns": [
                        "genre_primary",
                        "content_type",
                        "risk_band",
                        "sessions",
                        "unique_users",
                        "avg_progress",
                        "completion_rate",
                        "exposed_churn_rate",
                    ],
                    "order_by_cols": [],
                    "row_limit": 30,
                },
            ),
            chart(
                "REPORT: сегменты риска для управленческого отчета",
                "dashboard_risk_segment_summary",
                "table",
                {
                    "all_columns": [
                        "risk_band",
                        "users",
                        "churn_rate",
                        "avg_risk_score",
                        "revenue_at_risk",
                        "avg_completion_rate",
                        "avg_rec_ctr",
                        "avg_search_frustration",
                    ],
                    "order_by_cols": [],
                    "row_limit": 10,
                },
            ),
        ]
        db.session.flush()

        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "vkr-marketing-reports-dashboard")
            .one_or_none()
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="ВКР: отчеты для маркетинга",
                slug="vkr-marketing-reports-dashboard",
            )
            db.session.add(dashboard)

        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.dashboard_title = "ВКР: отчеты для маркетинга"
        dashboard.published = True
        dashboard.slices = charts
        dashboard.position_json = layout(charts)
        dashboard.json_metadata = json.dumps({"refresh_frequency": 0}, ensure_ascii=False)
        dashboard.description = (
            "Отчетный дашборд: аудитории кампаний, драйверы риска, конверсия рекомендаций, "
            "жанры для реактивации и сводка риск-сегментов."
        )

        db.session.commit()
        print("/superset/dashboard/vkr-marketing-reports-dashboard/")


if __name__ == "__main__":
    main()
