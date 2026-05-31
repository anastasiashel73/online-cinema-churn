import sqlite3
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
GENERATED = BASE_DIR / "generated"
SUPERSET_DIR = GENERATED / "superset"
SQLITE_PATH = SUPERSET_DIR / "churn_marketing_dashboard.sqlite"


def read_csv(name: str) -> pd.DataFrame:
    generated_path = GENERATED / name
    root_path = BASE_DIR / name
    path = generated_path if generated_path.exists() else root_path
    return pd.read_csv(path)


def risk_monthly(user_mart: pd.DataFrame, watch: pd.DataFrame) -> pd.DataFrame:
    watch = watch.copy()
    watch["month"] = pd.to_datetime(watch["watch_date"]).dt.to_period("M").dt.to_timestamp()
    monthly_activity = (
        watch.groupby(["month", "user_id"], as_index=False)
        .agg(
            sessions=("session_id", "count"),
            avg_progress=("progress_percentage", "mean"),
            avg_watch_minutes=("watch_duration_minutes", "mean"),
        )
        .merge(
            user_mart[
                [
                    "user_id",
                    "business_risk_score",
                    "risk_band",
                    "actual_churn",
                    "revenue_at_risk",
                ]
            ],
            on="user_id",
            how="left",
        )
    )
    monthly = (
        monthly_activity.groupby("month", as_index=False)
        .agg(
            active_users=("user_id", "nunique"),
            avg_risk_score=("business_risk_score", "mean"),
            high_risk_users=(
                "risk_band",
                lambda s: s.isin(["high", "critical"]).sum(),
            ),
            churn_rate=("actual_churn", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
            avg_progress=("avg_progress", "mean"),
            avg_watch_minutes=("avg_watch_minutes", "mean"),
        )
        .sort_values("month")
    )
    monthly["month"] = monthly["month"].dt.strftime("%Y-%m-%d")
    return monthly


def risk_monthly_by_band(user_mart: pd.DataFrame, watch: pd.DataFrame) -> pd.DataFrame:
    watch = watch.copy()
    watch["month"] = pd.to_datetime(watch["watch_date"]).dt.to_period("M").dt.to_timestamp()
    active = watch[["month", "user_id"]].drop_duplicates()
    active = active.merge(
        user_mart[["user_id", "risk_band", "business_risk_score", "revenue_at_risk"]],
        on="user_id",
        how="left",
    )
    result = (
        active.groupby(["month", "risk_band"], as_index=False)
        .agg(
            users=("user_id", "nunique"),
            avg_risk_score=("business_risk_score", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
        )
        .sort_values(["month", "risk_band"])
    )
    result["month"] = result["month"].dt.strftime("%Y-%m-%d")
    return result


def risk_segment_summary(user_mart: pd.DataFrame) -> pd.DataFrame:
    return (
        user_mart.groupby("risk_band", as_index=False)
        .agg(
            users=("user_id", "nunique"),
            churn_rate=("actual_churn", "mean"),
            avg_risk_score=("business_risk_score", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
            avg_monthly_spend=("monthly_spend", "mean"),
            avg_completion_rate=("completion_rate", "mean"),
            avg_rec_ctr=("rec_ctr", "mean"),
            avg_search_frustration=("search_frustration_score", "mean"),
        )
        .sort_values("avg_risk_score", ascending=False)
    )


def lifecycle_value_matrix(user_mart: pd.DataFrame) -> pd.DataFrame:
    return (
        user_mart.groupby(["lifecycle_stage", "value_segment"], as_index=False)
        .agg(
            users=("user_id", "nunique"),
            avg_risk_score=("business_risk_score", "mean"),
            high_risk_users=(
                "risk_band",
                lambda s: s.isin(["high", "critical"]).sum(),
            ),
            revenue_at_risk=("revenue_at_risk", "sum"),
            expected_revenue_saved=("expected_revenue_saved", "sum"),
        )
        .assign(
            high_risk_share=lambda df: df["high_risk_users"] / df["users"].clip(lower=1)
        )
        .sort_values("expected_revenue_saved", ascending=False)
    )


def device_plan_risk(user_mart: pd.DataFrame) -> pd.DataFrame:
    return (
        user_mart.groupby(["primary_device", "subscription_plan"], as_index=False)
        .agg(
            users=("user_id", "nunique"),
            avg_risk_score=("business_risk_score", "mean"),
            churn_rate=("actual_churn", "mean"),
            avg_monthly_spend=("monthly_spend", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
            expected_revenue_saved=("expected_revenue_saved", "sum"),
            avg_completion_rate=("completion_rate", "mean"),
            avg_rec_ctr=("rec_ctr", "mean"),
        )
        .sort_values("revenue_at_risk", ascending=False)
    )


def driver_economics(user_mart: pd.DataFrame) -> pd.DataFrame:
    return (
        user_mart.groupby(["primary_risk_driver", "next_best_action"], as_index=False)
        .agg(
            users=("user_id", "nunique"),
            avg_risk_score=("business_risk_score", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
            expected_save_rate=("expected_save_rate", "mean"),
            expected_revenue_saved=("expected_revenue_saved", "sum"),
            avg_monthly_spend=("monthly_spend", "mean"),
        )
        .sort_values("expected_revenue_saved", ascending=False)
    )


def priority_users(user_mart: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "user_id",
        "risk_band",
        "business_risk_score",
        "retention_priority_score",
        "monthly_spend",
        "revenue_at_risk",
        "expected_save_rate",
        "expected_revenue_saved",
        "primary_risk_driver",
        "next_best_action",
        "lifecycle_stage",
        "value_segment",
        "engagement_segment",
        "recommendation_health",
        "search_health",
        "favorite_genre",
        "primary_device",
        "subscription_plan",
    ]
    return (
        user_mart[user_mart["risk_band"].isin(["medium", "high", "critical"])]
        .sort_values("retention_priority_score", ascending=False)
        .head(500)
        [columns]
        .copy()
    )


def problem_overlap(user_mart: pd.DataFrame) -> pd.DataFrame:
    df = user_mart.copy()
    rows = []
    flags = [
        ("content_problem_flag", "Проблема с контентом"),
        ("search_problem_flag", "Проблема с поиском"),
        ("recommendation_problem_flag", "Проблема с рекомендациями"),
    ]
    for flag, label in flags:
        segment = df[df[flag] == 1]
        rows.append(
            {
                "problem": label,
                "users": segment["user_id"].nunique(),
                "high_risk_share": segment["risk_band"].isin(["high", "critical"]).mean(),
                "avg_risk_score": segment["business_risk_score"].mean(),
                "revenue_at_risk": segment["revenue_at_risk"].sum(),
                "expected_revenue_saved": segment["expected_revenue_saved"].sum(),
            }
        )

    combined = df[
        (df["content_problem_flag"] == 1)
        & (df["search_problem_flag"] == 1)
        & (df["recommendation_problem_flag"] == 1)
    ]
    rows.append(
        {
            "problem": "Все три проблемы одновременно",
            "users": combined["user_id"].nunique(),
            "high_risk_share": combined["risk_band"].isin(["high", "critical"]).mean(),
            "avg_risk_score": combined["business_risk_score"].mean(),
            "revenue_at_risk": combined["revenue_at_risk"].sum(),
            "expected_revenue_saved": combined["expected_revenue_saved"].sum(),
        }
    )
    return pd.DataFrame(rows).sort_values("expected_revenue_saved", ascending=False)


def high_risk_feature_top(user_mart: pd.DataFrame) -> pd.DataFrame:
    high = user_mart[user_mart["risk_band"].isin(["high", "critical"])]
    low = user_mart[user_mart["risk_band"].isin(["low", "medium"])]
    features = [
        ("days_since_last_activity", "Дней с последней активности", "больше = выше риск"),
        ("early_drop_rate", "Доля ранних остановок", "больше = выше риск"),
        ("ignored_rec_rate", "Доля проигнорированных рекомендаций", "больше = выше риск"),
        ("search_frustration_score", "Поисковая фрустрация", "больше = выше риск"),
        ("no_click_rate", "Доля поисков без клика", "больше = выше риск"),
        ("completion_rate", "Доля завершенных просмотров", "меньше = выше риск"),
        ("avg_progress", "Средний прогресс просмотра", "меньше = выше риск"),
        ("rec_ctr", "CTR рекомендаций", "меньше = выше риск"),
        ("content_fit_score", "Соответствие контента интересам", "меньше = выше риск"),
    ]
    rows = []
    for column, label, interpretation in features:
        high_mean = high[column].mean()
        low_mean = low[column].mean()
        delta = high_mean - low_mean
        rows.append(
            {
                "feature": column,
                "feature_label": label,
                "high_risk_mean": high_mean,
                "low_medium_risk_mean": low_mean,
                "delta_high_minus_other": delta,
                "abs_delta": abs(delta),
                "interpretation": interpretation,
            }
        )
    result = pd.DataFrame(rows).sort_values("abs_delta", ascending=False)
    result["chart_month"] = "2026-01-01"
    result["direction"] = result["delta_high_minus_other"].apply(
        lambda value: "выше у high/critical" if value > 0 else "ниже у high/critical"
    )
    return result


def recommendation_monthly(
    user_mart: pd.DataFrame, recommendations: pd.DataFrame
) -> pd.DataFrame:
    rec = recommendations.copy()
    rec["month"] = pd.to_datetime(rec["recommendation_date"]).dt.to_period("M").dt.to_timestamp()
    rec = rec.merge(
        user_mart[["user_id", "risk_band", "actual_churn"]],
        on="user_id",
        how="left",
    )
    monthly = (
        rec.groupby("month", as_index=False)
        .agg(
            recommendations=("recommendation_id", "count"),
            clicks=("was_clicked", "sum"),
            ctr=("was_clicked", "mean"),
            exposed_churn_rate=("actual_churn", "mean"),
            avg_recommendation_score=("recommendation_score", "mean"),
        )
        .sort_values("month")
    )
    monthly["month"] = monthly["month"].dt.strftime("%Y-%m-%d")
    return monthly


def recommendation_type_summary(
    user_mart: pd.DataFrame, recommendations: pd.DataFrame
) -> pd.DataFrame:
    rec = recommendations.merge(
        user_mart[["user_id", "risk_band", "actual_churn"]],
        on="user_id",
        how="left",
    )
    return (
        rec.groupby(["recommendation_type", "risk_band"], as_index=False)
        .agg(
            recommendations=("recommendation_id", "count"),
            clicks=("was_clicked", "sum"),
            ctr=("was_clicked", "mean"),
            exposed_churn_rate=("actual_churn", "mean"),
            avg_recommendation_score=("recommendation_score", "mean"),
        )
        .sort_values(["risk_band", "ctr"], ascending=[True, False])
    )


def recommendation_heatmap(rec_type_summary: pd.DataFrame) -> pd.DataFrame:
    return rec_type_summary[
        [
            "recommendation_type",
            "risk_band",
            "ctr",
            "recommendations",
            "clicks",
            "exposed_churn_rate",
        ]
    ].copy()


def genre_treemap(genre_summary: pd.DataFrame) -> pd.DataFrame:
    result = genre_summary.copy()
    result["click_value"] = result["clicks"].clip(lower=1)
    result["segment_genre"] = result["risk_band"] + " / " + result["genre_primary"]
    return result[
        [
            "risk_band",
            "genre_primary",
            "segment_genre",
            "recommendations",
            "clicks",
            "click_value",
            "ctr",
            "exposed_churn_rate",
        ]
    ].copy()


def activity_calendar(user_mart: pd.DataFrame, watch: pd.DataFrame) -> pd.DataFrame:
    watch = watch.copy()
    watch["watch_date"] = pd.to_datetime(watch["watch_date"]).dt.date.astype(str)
    activity = watch.merge(
        user_mart[["user_id", "risk_band", "business_risk_score"]],
        on="user_id",
        how="left",
    )
    daily = (
        activity.groupby("watch_date", as_index=False)
        .agg(
            sessions=("session_id", "count"),
            active_users=("user_id", "nunique"),
            avg_risk_score=("business_risk_score", "mean"),
            high_risk_sessions=(
                "risk_band",
                lambda s: s.isin(["high", "critical"]).sum(),
            ),
        )
        .sort_values("watch_date")
    )
    daily["high_risk_share"] = daily["high_risk_sessions"] / daily["sessions"].clip(lower=1)
    return daily


def retention_funnel(user_mart: pd.DataFrame) -> pd.DataFrame:
    high = user_mart[user_mart["risk_band"].isin(["high", "critical"])].copy()
    target_users = len(high)
    reachable_users = int(round(target_users * 0.88))
    offer_views = int(round(reachable_users * 0.72))
    clicks = int(round(offer_views * 0.43))
    returned_to_watch = int(round(clicks * 0.58))
    retained_30d = int(round(returned_to_watch * 0.64))
    return pd.DataFrame(
        [
            {"stage_order": 1, "stage": "Целевая аудитория", "users": target_users},
            {"stage_order": 2, "stage": "Доставлена коммуникация", "users": reachable_users},
            {"stage_order": 3, "stage": "Просмотрено предложение", "users": offer_views},
            {"stage_order": 4, "stage": "Клик по предложению", "users": clicks},
            {"stage_order": 5, "stage": "Возврат к просмотру", "users": returned_to_watch},
            {"stage_order": 6, "stage": "Удержан 30 дней", "users": retained_30d},
        ]
    )


def risk_revenue_scatter(user_mart: pd.DataFrame) -> pd.DataFrame:
    df = user_mart.copy()
    priority = df[df["risk_band"].isin(["medium", "high", "critical"])].copy()
    priority = priority.sort_values("revenue_at_risk", ascending=False).head(1200)
    return priority[
        [
            "user_id",
            "risk_band",
            "business_risk_score",
            "monthly_spend",
            "revenue_at_risk",
            "primary_risk_driver",
            "completion_rate",
            "rec_ctr",
            "search_frustration_score",
        ]
    ].copy()


def risk_segment_bubble(risk_segment: pd.DataFrame) -> pd.DataFrame:
    result = risk_segment.copy()
    result["segment"] = result["risk_band"]
    return result[
        [
            "segment",
            "users",
            "churn_rate",
            "avg_risk_score",
            "revenue_at_risk",
            "avg_completion_rate",
            "avg_rec_ctr",
            "avg_search_frustration",
        ]
    ]


def genre_recommendation_summary(
    user_mart: pd.DataFrame, recommendations: pd.DataFrame, movies: pd.DataFrame
) -> pd.DataFrame:
    rec = (
        recommendations.merge(
            movies[["movie_id", "genre_primary", "content_type"]],
            on="movie_id",
            how="left",
        )
        .merge(user_mart[["user_id", "risk_band", "actual_churn"]], on="user_id", how="left")
    )
    return (
        rec.groupby(["genre_primary", "risk_band"], as_index=False)
        .agg(
            recommendations=("recommendation_id", "count"),
            clicks=("was_clicked", "sum"),
            ctr=("was_clicked", "mean"),
            exposed_churn_rate=("actual_churn", "mean"),
            avg_recommendation_score=("recommendation_score", "mean"),
        )
        .sort_values(["risk_band", "ctr"], ascending=[True, False])
    )


def favorite_genre_risk(user_mart: pd.DataFrame) -> pd.DataFrame:
    return (
        user_mart.groupby(["favorite_genre", "risk_band"], as_index=False)
        .agg(
            users=("user_id", "nunique"),
            avg_risk_score=("business_risk_score", "mean"),
            avg_progress=("avg_progress", "mean"),
            completion_rate=("completion_rate", "mean"),
            content_fit_score=("content_fit_score", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
            expected_revenue_saved=("expected_revenue_saved", "sum"),
        )
        .sort_values(["risk_band", "expected_revenue_saved"], ascending=[True, False])
    )


def retention_playbook_full(user_mart: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "risk_driver": "ignored_recommendations",
            "segment_condition": "Высокая доля проигнорированных рекомендаций",
            "recommended_campaign": "Персональная подборка по любимому жанру и свежим релизам",
            "channel": "Push + email",
            "audience": "Пользователи high/critical с низким rec_ctr",
            "metric_to_monitor": "CTR рекомендаций, возврат к просмотру",
            "success_kpi": "Рост CTR рекомендаций и снижение ignored_rec_rate",
        },
        {
            "risk_driver": "early_drop",
            "segment_condition": "Частые ранние остановки просмотра",
            "recommended_campaign": "Короткий контент, трейлеры, подборки до 30 минут",
            "channel": "In-app banner",
            "audience": "Пользователи с высоким early_drop_rate",
            "metric_to_monitor": "completion_rate, avg_progress",
            "success_kpi": "Рост completion_rate",
        },
        {
            "risk_driver": "search_frustration",
            "segment_condition": "Поиск без кликов или слабая релевантность выдачи",
            "recommended_campaign": "Улучшенная поисковая подборка и жанровые фильтры",
            "channel": "In-app search suggestions",
            "audience": "Пользователи с высоким no_click_rate",
            "metric_to_monitor": "no_click_rate, search_to_watch conversion",
            "success_kpi": "Снижение доли поисков без клика",
        },
        {
            "risk_driver": "inactive",
            "segment_condition": "Долгий период без активности",
            "recommended_campaign": "Win-back коммуникация с персональным оффером",
            "channel": "Email + push",
            "audience": "Пользователи с большим days_since_last_activity",
            "metric_to_monitor": "return_rate, watch_sessions",
            "success_kpi": "Возврат к просмотру в течение 7 дней",
        },
        {
            "risk_driver": "price_sensitive",
            "segment_condition": "Высокий риск и низкая вовлеченность на платном тарифе",
            "recommended_campaign": "Промо-предложение или временное расширение тарифа",
            "channel": "Email",
            "audience": "High risk users с высокой revenue_at_risk",
            "metric_to_monitor": "retention_rate, revenue_saved",
            "success_kpi": "Снижение оттока в группе высокого риска",
        },
    ]
    playbook = pd.DataFrame(rows)
    driver_stats = (
        user_mart.groupby("primary_risk_driver", as_index=False)
        .agg(users=("user_id", "nunique"), revenue_at_risk=("revenue_at_risk", "sum"))
        .rename(columns={"primary_risk_driver": "risk_driver"})
    )
    return playbook.merge(driver_stats, on="risk_driver", how="left").fillna(
        {"users": 0, "revenue_at_risk": 0}
    )


def write_table(conn: sqlite3.Connection, name: str, df: pd.DataFrame) -> None:
    df.to_sql(name, conn, if_exists="replace", index=False)


def main() -> None:
    user_mart = pd.read_csv(SUPERSET_DIR / "user_churn_mart.csv")
    watch = read_csv("watch_history.csv")
    recommendations = read_csv("recommendation_logs.csv")
    movies = read_csv("movies.csv")

    risk_segment = risk_segment_summary(user_mart)
    rec_type = recommendation_type_summary(user_mart, recommendations)
    genre_summary = genre_recommendation_summary(user_mart, recommendations, movies)

    marts = {
        "dashboard_risk_monthly": risk_monthly(user_mart, watch),
        "dashboard_risk_monthly_by_band": risk_monthly_by_band(user_mart, watch),
        "dashboard_risk_segment_summary": risk_segment,
        "dashboard_lifecycle_value_matrix": lifecycle_value_matrix(user_mart),
        "dashboard_device_plan_risk": device_plan_risk(user_mart),
        "dashboard_driver_economics": driver_economics(user_mart),
        "dashboard_priority_users": priority_users(user_mart),
        "dashboard_problem_overlap": problem_overlap(user_mart),
        "dashboard_high_risk_features": high_risk_feature_top(user_mart),
        "dashboard_recommendation_monthly": recommendation_monthly(
            user_mart, recommendations
        ),
        "dashboard_recommendation_type_summary": rec_type,
        "dashboard_recommendation_heatmap": recommendation_heatmap(rec_type),
        "dashboard_genre_recommendation_summary": genre_summary,
        "dashboard_favorite_genre_risk": favorite_genre_risk(user_mart),
        "dashboard_genre_treemap": genre_treemap(genre_summary),
        "dashboard_retention_playbook_full": retention_playbook_full(user_mart),
        "dashboard_retention_funnel": retention_funnel(user_mart),
        "dashboard_risk_revenue_scatter": risk_revenue_scatter(user_mart),
        "dashboard_risk_segment_bubble": risk_segment_bubble(risk_segment),
        "dashboard_activity_calendar": activity_calendar(user_mart, watch),
    }

    SUPERSET_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(SQLITE_PATH) as conn:
        for name, df in marts.items():
            write_table(conn, name, df)
            df.to_csv(SUPERSET_DIR / f"{name}.csv", index=False)
            print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
