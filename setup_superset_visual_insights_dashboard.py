import json
import sqlite3
import uuid
from pathlib import Path

from superset.app import create_app


BASE_DIR = Path(__file__).resolve().parent
MART_DB = BASE_DIR / "generated" / "superset" / "churn_marketing_dashboard.sqlite"
SQLALCHEMY_URI = f"sqlite:///{MART_DB}"


TABLES = {
    "dashboard_risk_monthly_by_band": "month",
    "dashboard_recommendation_heatmap": None,
    "dashboard_high_risk_features": "chart_month",
    "dashboard_risk_revenue_scatter": None,
    "dashboard_risk_segment_bubble": None,
    "dashboard_genre_treemap": None,
    "dashboard_retention_funnel": None,
    "dashboard_activity_calendar": "watch_date",
    "dashboard_retention_playbook_full": None,
    "dashboard_lifecycle_value_matrix": None,
    "dashboard_device_plan_risk": None,
    "dashboard_driver_economics": None,
    "dashboard_priority_users": None,
    "dashboard_problem_overlap": None,
}


def sql_metric(label: str, expression: str) -> dict:
    return {"label": label, "expressionType": "SQL", "sqlExpression": expression}


def chart_params(dataset_id: int, viz_type: str, payload: dict) -> str:
    return json.dumps(
        {
            "datasource": f"{dataset_id}__table",
            "viz_type": viz_type,
            "time_range": "No filter",
            "adhoc_filters": [],
            "row_limit": 500,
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

    rows = [
        (charts[0:2], [8, 4], 46),
        (charts[2:4], [6, 6], 44),
        (charts[4:6], [6, 6], 44),
        (charts[6:8], [6, 6], 44),
        (charts[8:10], [6, 6], 40),
        (charts[10:12], [6, 6], 40),
        (charts[12:13], [12], 36),
    ]

    for row_index, (row_charts, widths, height) in enumerate(rows):
        if not row_charts:
            continue
        row_id = f"ROW-{row_index}"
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
                    "width": widths[column_index],
                },
            }
            result[chart_id] = {
                "type": "CHART",
                "id": chart_id,
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", row_id, column_id],
                "meta": {
                    "chartId": chart.id,
                    "height": height,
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
            item = (
                db.session.query(SqlaTable)
                .filter(SqlaTable.database_id == database.id, SqlaTable.table_name == table_name)
                .one_or_none()
            )
            if item is None:
                item = SqlaTable(table_name=table_name, database=database)
                db.session.add(item)

            item.main_dttm_col = dttm_col
            item.description = f"Визуальная витрина ВКР: {table_name}"
            existing = {column.column_name: column for column in item.columns}
            for column_name, column_type in sqlite_columns(table_name):
                column = existing.get(column_name)
                if column is None:
                    column = TableColumn(column_name=column_name, table=item)
                    db.session.add(column)
                column.type = column_type
                column.is_dttm = column_name == dttm_col
                column.groupby = True
                column.filterable = True
                column.is_active = True
            return item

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
                "VIS: динамика risk band по месяцам",
                "dashboard_risk_monthly_by_band",
                "echarts_timeseries_line",
                {
                    "granularity_sqla": "month",
                    "time_grain_sqla": "P1M",
                    "metrics": [sql_metric("Пользователи", "SUM(users)")],
                    "groupby": ["risk_band"],
                    "show_value": False,
                    "stack": True,
                    "row_limit": 500,
                },
            ),
            chart(
                "VIS: карта сегментов риска",
                "dashboard_risk_segment_bubble",
                "bubble",
                {
                    "series": "segment",
                    "entity": "segment",
                    "x": sql_metric("Средний risk score", "AVG(avg_risk_score)"),
                    "y": sql_metric("Churn rate", "AVG(churn_rate)"),
                    "size": sql_metric("Выручка под риском", "SUM(revenue_at_risk)"),
                    "max_bubble_size": "50",
                    "x_axis_label": "Средний risk score",
                    "y_axis_label": "Фактический churn rate",
                },
            ),
            chart(
                "VIS: heatmap CTR рекомендаций",
                "dashboard_recommendation_heatmap",
                "heatmap_v2",
                {
                    "x_axis": "risk_band",
                    "groupby": ["recommendation_type"],
                    "metric": sql_metric("CTR", "AVG(ctr)"),
                    "normalize_across": "heatmap",
                    "show_legend": True,
                    "show_values": True,
                    "show_percentage": True,
                    "row_limit": 500,
                },
            ),
            chart(
                "VIS: топ факторов высокого риска",
                "dashboard_high_risk_features",
                "echarts_timeseries_bar",
                {
                    "granularity_sqla": "chart_month",
                    "time_grain_sqla": "P1M",
                    "metrics": [sql_metric("Разрыв", "AVG(abs_delta)")],
                    "groupby": ["feature_label"],
                    "orientation": "horizontal",
                    "show_value": True,
                    "row_limit": 20,
                },
            ),
            chart(
                "VIS: риск и выручка пользователя",
                "dashboard_risk_revenue_scatter",
                "bubble",
                {
                    "series": "risk_band",
                    "entity": "user_id",
                    "x": sql_metric("Risk score", "AVG(business_risk_score)"),
                    "y": sql_metric("Ежемесячный платеж", "AVG(monthly_spend)"),
                    "size": sql_metric("Выручка под риском", "SUM(revenue_at_risk)"),
                    "max_bubble_size": "32",
                    "x_axis_label": "Risk score",
                    "y_axis_label": "Ежемесячный платеж",
                    "row_limit": 1200,
                },
            ),
            chart(
                "VIS: treemap жанров и риска",
                "dashboard_genre_treemap",
                "treemap_v2",
                {
                    "groupby": ["risk_band", "genre_primary"],
                    "metric": sql_metric("Клики", "SUM(click_value)"),
                    "row_limit": 100,
                },
            ),
            chart(
                "VIS: воронка retention",
                "dashboard_retention_funnel",
                "funnel",
                {
                    "groupby": ["stage"],
                    "metric": sql_metric("Пользователи", "SUM(users)"),
                    "percent_calculation_type": "first_step",
                    "show_labels": True,
                    "row_limit": 20,
                },
            ),
            chart(
                "VIS: календарь активности и риска",
                "dashboard_activity_calendar",
                "echarts_timeseries_line",
                {
                    "granularity_sqla": "watch_date",
                    "time_grain_sqla": "P1D",
                    "metrics": [
                        sql_metric("Сессии", "SUM(sessions)"),
                        sql_metric("Доля high+ сессий", "AVG(high_risk_share)"),
                    ],
                    "groupby": [],
                    "row_limit": 1200,
                },
            ),
            chart(
                "VIS: retention playbook",
                "dashboard_retention_playbook_full",
                "table",
                {
                    "all_columns": [
                        "risk_driver",
                        "segment_condition",
                        "recommended_campaign",
                        "channel",
                        "metric_to_monitor",
                        "success_kpi",
                        "users",
                        "revenue_at_risk",
                    ],
                    "order_by_cols": [],
                    "row_limit": 10,
                },
            ),
            chart(
                "VIS: lifecycle x value matrix",
                "dashboard_lifecycle_value_matrix",
                "heatmap_v2",
                {
                    "x_axis": "value_segment",
                    "groupby": ["lifecycle_stage"],
                    "metric": sql_metric("Доля high+ риска", "AVG(high_risk_share)"),
                    "normalize_across": "heatmap",
                    "show_legend": True,
                    "show_values": True,
                    "show_percentage": True,
                    "row_limit": 200,
                },
            ),
            chart(
                "VIS: экономика драйверов риска",
                "dashboard_driver_economics",
                "treemap_v2",
                {
                    "groupby": ["primary_risk_driver", "next_best_action"],
                    "metric": sql_metric("Ожидаемо сохраненная выручка", "SUM(expected_revenue_saved)"),
                    "row_limit": 50,
                },
            ),
            chart(
                "VIS: устройства и тарифы",
                "dashboard_device_plan_risk",
                "heatmap_v2",
                {
                    "x_axis": "subscription_plan",
                    "groupby": ["primary_device"],
                    "metric": sql_metric("Средний риск", "AVG(avg_risk_score)"),
                    "normalize_across": "heatmap",
                    "show_legend": True,
                    "show_values": True,
                    "show_percentage": False,
                    "row_limit": 200,
                },
            ),
            chart(
                "VIS: пересечение продуктовых проблем",
                "dashboard_problem_overlap",
                "table",
                {
                    "all_columns": [
                        "problem",
                        "users",
                        "high_risk_share",
                        "avg_risk_score",
                        "revenue_at_risk",
                        "expected_revenue_saved",
                    ],
                    "order_by_cols": [],
                    "row_limit": 10,
                },
            ),
            chart(
                "VIS: приоритетные пользователи для кампаний",
                "dashboard_priority_users",
                "table",
                {
                    "all_columns": [
                        "user_id",
                        "risk_band",
                        "retention_priority_score",
                        "revenue_at_risk",
                        "expected_revenue_saved",
                        "primary_risk_driver",
                        "next_best_action",
                        "lifecycle_stage",
                        "value_segment",
                    ],
                    "order_by_cols": [],
                    "row_limit": 50,
                },
            ),
        ]
        db.session.flush()

        dashboard = (
            db.session.query(Dashboard)
            .filter(Dashboard.slug == "vkr-visual-insights-dashboard")
            .one_or_none()
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title="ВКР: визуальные выводы по оттоку",
                slug="vkr-visual-insights-dashboard",
            )
            db.session.add(dashboard)

        dashboard.uuid = dashboard.uuid or uuid.uuid4()
        dashboard.dashboard_title = "ВКР: визуальные выводы по оттоку"
        dashboard.published = True
        dashboard.slices = charts
        dashboard.position_json = layout(charts)
        dashboard.json_metadata = json.dumps({"refresh_frequency": 0}, ensure_ascii=False)
        dashboard.description = (
            "Визуальный дашборд для демонстрации продуктовых и маркетинговых выводов: "
            "динамика риск-сегментов, факторы высокого риска, рекомендации, жанры, "
            "выручка под риском и retention funnel."
        )

        db.session.commit()
        print("/superset/dashboard/vkr-visual-insights-dashboard/")


if __name__ == "__main__":
    main()
