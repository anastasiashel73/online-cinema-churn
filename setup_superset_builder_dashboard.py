import json
import sqlite3
import uuid
from pathlib import Path

from superset.app import create_app


BASE_DIR = Path(__file__).resolve().parent
MART_DB = BASE_DIR / "generated" / "superset" / "churn_marketing_dashboard.sqlite"
SQLALCHEMY_URI = f"sqlite:///{MART_DB}"


DASHBOARD_TABLES = {
    "user_churn_mart": None,
    "dashboard_risk_monthly": "month",
    "dashboard_risk_segment_summary": None,
    "dashboard_high_risk_features": None,
    "dashboard_recommendation_monthly": "month",
    "dashboard_recommendation_type_summary": None,
    "dashboard_genre_recommendation_summary": None,
    "dashboard_retention_playbook_full": None,
}


def sql_metric(label: str, expression: str) -> dict:
    return {
        "label": label,
        "expressionType": "SQL",
        "sqlExpression": expression,
    }


def params(dataset_id: int, viz_type: str, payload: dict) -> str:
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
        grid_children.append(row_id)
        column_ids = []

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
                    "width": 6 if len(row_charts) > 1 else 12,
                },
            }
            result[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": 28 if chart.viz_type == "big_number_total" else 42,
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

        def get_dataset(table_name: str, main_dttm_col: str | None = None) -> SqlaTable:
            dataset = (
                db.session.query(SqlaTable)
                .filter(
                    SqlaTable.database_id == database.id,
                    SqlaTable.table_name == table_name,
                )
                .one_or_none()
            )
            if dataset is None:
                dataset = SqlaTable(table_name=table_name, database=database)
                db.session.add(dataset)
            dataset.main_dttm_col = main_dttm_col
            dataset.description = f"Витрина дашборда ВКР: {table_name}"

            existing = {column.column_name: column for column in dataset.columns}
            for column_name, column_type in sqlite_columns(table_name):
                column = existing.get(column_name)
                if column is None:
                    column = TableColumn(column_name=column_name, table=dataset)
                    db.session.add(column)
                column.type = column_type
                column.is_dttm = column_name == main_dttm_col
                column.groupby = True
                column.filterable = True
                column.is_active = True
            return dataset

        datasets = {
            table_name: get_dataset(table_name, main_dttm_col)
            for table_name, main_dttm_col in DASHBOARD_TABLES.items()
        }
        db.session.flush()

        user_dataset = datasets["user_churn_mart"]
        risk_monthly_dataset = datasets["dashboard_risk_monthly"]
        risk_segment_dataset = datasets["dashboard_risk_segment_summary"]
        high_risk_features_dataset = datasets["dashboard_high_risk_features"]
        recommendation_monthly_dataset = datasets["dashboard_recommendation_monthly"]
        recommendation_type_dataset = datasets["dashboard_recommendation_type_summary"]
        genre_recommendation_dataset = datasets["dashboard_genre_recommendation_summary"]
        playbook_dataset = datasets["dashboard_retention_playbook_full"]

        def upsert_chart(name: str, dataset: SqlaTable, viz_type: str, payload: dict):
            chart = db.session.query(Slice).filter(Slice.slice_name == name).one_or_none()
            if chart is None:
                chart = Slice(slice_name=name)
                db.session.add(chart)
            chart.datasource_id = dataset.id
            chart.datasource_type = "table"
            chart.datasource_name = dataset.table_name
            chart.viz_type = viz_type
            chart.params = params(dataset.id, viz_type, payload)
            return chart

        charts = [
            upsert_chart(
                "KPI: пользователи в базе",
                user_dataset,
                "big_number_total",
                {"metric": sql_metric("Пользователи", "COUNT(*)")},
            ),
            upsert_chart(
                "KPI: средний риск оттока",
                user_dataset,
                "big_number_total",
                {"metric": sql_metric("Средний риск", "AVG(business_risk_score)")},
            ),
            upsert_chart(
                "KPI: выручка под риском",
                user_dataset,
                "big_number_total",
                {"metric": sql_metric("Revenue at risk", "SUM(revenue_at_risk)")},
            ),
            upsert_chart(
                "KPI: пользователи высокого риска",
                user_dataset,
                "big_number_total",
                {
                    "metric": sql_metric(
                        "High+ risk users",
                        "SUM(CASE WHEN risk_band IN ('high', 'critical') THEN 1 ELSE 0 END)",
                    )
                },
            ),
            upsert_chart(
                "Риск: распределение пользователей по сегментам",
                risk_segment_dataset,
                "pie",
                {
                    "groupby": ["risk_band"],
                    "metric": sql_metric("Пользователи", "SUM(users)"),
                    "show_labels": True,
                    "donut": True,
                },
            ),
            upsert_chart(
                "Риск: динамика среднего риска по месяцам",
                risk_monthly_dataset,
                "echarts_timeseries_line",
                {
                    "granularity_sqla": "month",
                    "time_grain_sqla": "P1M",
                    "metrics": [sql_metric("Средний риск", "AVG(avg_risk_score)")],
                    "groupby": [],
                    "row_limit": 100,
                },
            ),
            upsert_chart(
                "Риск: сегменты и выручка под риском",
                risk_segment_dataset,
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
            upsert_chart(
                "Риск: топ признаков высокого риска",
                high_risk_features_dataset,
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
            upsert_chart(
                "Рекомендации: динамика CTR по месяцам",
                recommendation_monthly_dataset,
                "echarts_timeseries_line",
                {
                    "granularity_sqla": "month",
                    "time_grain_sqla": "P1M",
                    "metrics": [sql_metric("CTR", "AVG(ctr)")],
                    "groupby": [],
                    "row_limit": 100,
                },
            ),
            upsert_chart(
                "Рекомендации: конверсия по типам",
                recommendation_type_dataset,
                "pie",
                {
                    "groupby": ["recommendation_type"],
                    "metric": sql_metric("Клики", "SUM(clicks)"),
                    "show_labels": True,
                    "donut": True,
                    "row_limit": 10,
                },
            ),
            upsert_chart(
                "Рекомендации: эффективность по типам и риску",
                recommendation_type_dataset,
                "table",
                {
                    "all_columns": [
                        "risk_band",
                        "recommendation_type",
                        "recommendations",
                        "clicks",
                        "ctr",
                        "exposed_churn_rate",
                        "avg_recommendation_score",
                    ],
                    "order_by_cols": [],
                    "row_limit": 30,
                },
            ),
            upsert_chart(
                "Рекомендации: жанры и реакция пользователей",
                genre_recommendation_dataset,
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
                    "row_limit": 10,
                },
            ),
            upsert_chart(
                "Retention playbook: сценарии удержания",
                playbook_dataset,
                "table",
                {
                    "all_columns": [
                        "segment_condition",
                        "risk_driver",
                        "recommended_campaign",
                        "channel",
                        "metric_to_monitor",
                        "success_kpi",
                        "users",
                        "revenue_at_risk",
                    ],
                    "order_by_cols": [],
                    "row_limit": 20,
                },
            ),
        ]
        db.session.flush()

        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "vkr-churn-builder-dashboard")
            .one_or_none()
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="ВКР: маркетинговая аналитика оттока",
                slug="vkr-churn-builder-dashboard",
            )
            db.session.add(dashboard)

        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.published = True
        dashboard.slices = charts
        dashboard.position_json = layout(charts)
        dashboard.json_metadata = json.dumps({"refresh_frequency": 0}, ensure_ascii=False)
        dashboard.dashboard_title = "ВКР: маркетинговая аналитика оттока"
        dashboard.description = (
            "Дашборд для маркетологов: риск-сегменты, динамика риска, факторы высокого "
            "риска, эффективность рекомендаций по типам и жанрам, а также retention playbook."
        )

        db.session.commit()
        print("/superset/dashboard/vkr-churn-builder-dashboard/")


if __name__ == "__main__":
    main()
