import json
import uuid
from pathlib import Path

from superset.app import create_app


BASE_DIR = Path(__file__).resolve().parent
MART_DB = BASE_DIR / "generated" / "superset" / "churn_marketing_dashboard.sqlite"
SQLALCHEMY_URI = f"sqlite:///{MART_DB}"


def metric(label: str, sql: str) -> dict:
    return {"label": label, "expressionType": "SQL", "sqlExpression": sql}


def chart_params(dataset_id: int, viz_type: str, params: dict) -> str:
    return json.dumps(
        {
            "datasource": f"{dataset_id}__table",
            "viz_type": viz_type,
            "time_range": "No filter",
            "adhoc_filters": [],
            "row_limit": 100,
            **params,
        },
        ensure_ascii=False,
    )


def position_json(charts: list) -> str:
    root_children = []
    layout = {
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": root_children},
    }
    for index in range(0, len(charts), 2):
        row_id = f"ROW-{index}"
        row_charts = charts[index : index + 2]
        column_ids = []
        root_children.append(row_id)

        for column_index, chart in enumerate(row_charts):
            chart_id = f"CHART-{chart.id}"
            column_id = f"COLUMN-{index}-{column_index}"
            column_ids.append(column_id)
            layout[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [chart_id],
                "parents": ["ROOT_ID", "GRID_ID", row_id],
                "meta": {
                    "background": "BACKGROUND_TRANSPARENT",
                    "width": 6 if len(row_charts) == 2 else 12,
                },
            }
            layout[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": 42,
                    "sliceName": chart.slice_name,
                    "width": 12,
                    "uuid": str(chart.uuid),
                },
            }

        layout[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": column_ids,
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }
    layout["DASHBOARD_VERSION_KEY"] = "v2"
    return json.dumps(layout, ensure_ascii=False)


def main() -> None:
    app = create_app()
    with app.app_context():
        from superset import db
        from superset.connectors.sqla.models import SqlaTable, TableColumn, SqlMetric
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

        def dataset(table_name: str) -> SqlaTable:
            item = (
                db.session.query(SqlaTable)
                .filter(SqlaTable.database_id == database.id, SqlaTable.table_name == table_name)
                .one()
            )
            return item

        user_ds = dataset("user_churn_mart")
        model_ds = dataset("model_comparison")

        def upsert_chart(name: str, ds: SqlaTable, viz_type: str, params: dict) -> Slice:
            chart = db.session.query(Slice).filter(Slice.slice_name == name).one_or_none()
            if chart is None:
                chart = Slice(slice_name=name)
                db.session.add(chart)
            chart.datasource_id = ds.id
            chart.datasource_type = "table"
            chart.datasource_name = ds.table_name
            chart.viz_type = viz_type
            chart.params = chart_params(ds.id, viz_type, params)
            return chart

        charts = [
            upsert_chart(
                "SMOKE KPI: пользователи",
                user_ds,
                "big_number_total",
                {"metric": metric("Пользователи", "COUNT(*)")},
            ),
            upsert_chart(
                "SMOKE KPI: средний риск",
                user_ds,
                "big_number_total",
                {"metric": metric("Средний риск", "AVG(business_risk_score)")},
            ),
            upsert_chart(
                "SMOKE: пользователи по риску",
                user_ds,
                "pie",
                {
                    "groupby": ["risk_band"],
                    "metric": metric("Пользователи", "COUNT(*)"),
                    "show_labels": True,
                },
            ),
            upsert_chart(
                "SMOKE: качество моделей",
                model_ds,
                "table",
                {
                    "all_columns": ["model_name", "auc", "ap", "f1", "accuracy"],
                    "order_by_cols": [],
                    "row_limit": 20,
                },
            ),
        ]
        db.session.flush()

        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "vkr-churn-smoke-dashboard")
            .one_or_none()
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="ВКР: быстрый тест дашборда оттока",
                slug="vkr-churn-smoke-dashboard",
            )
            db.session.add(dashboard)

        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.published = True
        dashboard.slices = charts
        dashboard.position_json = position_json(charts)
        dashboard.json_metadata = json.dumps({"refresh_frequency": 0}, ensure_ascii=False)
        dashboard.description = "Минимальный дашборд для проверки работы Superset и витрин."

        db.session.commit()
        print("Compact dashboard is ready: /superset/dashboard/vkr-churn-smoke-dashboard/")


if __name__ == "__main__":
    main()
