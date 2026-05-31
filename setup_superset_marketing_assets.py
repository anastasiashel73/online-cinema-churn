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
    dataset.description = f"Витрина проекта ВКР: {table_name}"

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
                verbose_name="Количество строк",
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
    chart.description = "График для дашборда ВКР по прогнозированию оттока"
    return chart


def build_position_json(charts: list[Slice]) -> str:
    children = []
    metadata = {
        "CHART-ROOT": {"type": "ROOT", "id": "CHART-ROOT", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": children},
    }

    for index in range(0, len(charts), 2):
        row_id = f"ROW-{index}"
        row_charts = charts[index : index + 2]
        column_ids = []
        children.append(row_id)

        for column_index, chart in enumerate(row_charts):
            chart_id = f"CHART-{chart.id}"
            column_id = f"COLUMN-{index}-{column_index}"
            column_ids.append(column_id)
            metadata[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [chart_id],
                "parents": ["CHART-ROOT", "GRID_ID", row_id],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "width": 6 if len(row_charts) == 2 else 12,
                },
            }
            metadata[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["CHART-ROOT", "GRID_ID", row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": 48,
                    "sliceName": chart.slice_name,
                    "width": 12,
                    "uuid": str(chart.uuid),
                },
            }

        metadata[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": column_ids,
            "parents": ["CHART-ROOT", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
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

        charts = [
            upsert_chart(
                "KPI: количество пользователей",
                datasets["user_churn_mart"],
                "big_number_total",
                {"metric": metric("Пользователи", "COUNT(*)")},
            ),
            upsert_chart(
                "KPI: средний риск оттока",
                datasets["user_churn_mart"],
                "big_number_total",
                {"metric": metric("Средний риск", "AVG(business_risk_score)")},
            ),
            upsert_chart(
                "Распределение пользователей по сегментам риска",
                datasets["user_churn_mart"],
                "pie",
                {
                    "groupby": ["risk_band"],
                    "metric": metric("Пользователи", "COUNT(*)"),
                    "show_labels": True,
                },
            ),
            upsert_chart(
                "Сравнение качества моделей",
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
                    "order_by_cols": [],
                    "row_limit": 20,
                },
            ),
            upsert_chart(
                "CTR рекомендаций по сегментам риска",
                datasets["recommendation_performance"],
                "table",
                {
                    "all_columns": [
                        "risk_band",
                        "recommendation_type",
                        "algorithm_version",
                        "recommendations",
                        "ctr",
                        "exposed_churn_rate",
                    ],
                    "order_by_cols": [],
                    "row_limit": 30,
                },
            ),
        ]
        superset_db.session.flush()

        dashboard = (
            superset_db.session.query(Dashboard)
            .filter(Dashboard.dashboard_title == "ВКР: прогнозирование оттока пользователей онлайн-кинотеатра")
            .one_or_none()
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="ВКР: прогнозирование оттока пользователей онлайн-кинотеатра",
                slug="vkr-churn-marketing-dashboard",
            )
            superset_db.session.add(dashboard)

        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.published = True
        dashboard.description = (
            "Дашборд для анализа риска оттока, качества моделей, реакции на рекомендации "
            "и продуктовых сценариев удержания пользователей онлайн-кинотеатра."
        )
        dashboard.slices = charts
        dashboard.position_json = build_position_json(charts)
        dashboard.json_metadata = json.dumps(
            {
                "label_colors": {},
                "timed_refresh_immune_slices": [],
                "expanded_slices": {},
                "refresh_frequency": 0,
            },
            ensure_ascii=False,
        )

        superset_db.session.commit()

        print("Superset assets are ready")
        print(f"Database: {database.database_name}")
        print("Datasets:", ", ".join(DATASET_NAMES))
        print(f"Dashboard: {dashboard.dashboard_title}")


if __name__ == "__main__":
    main()
