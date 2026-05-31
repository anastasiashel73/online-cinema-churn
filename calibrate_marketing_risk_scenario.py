import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
SUPERSET_DIR = BASE_DIR / "generated" / "superset"
SQLITE_PATH = SUPERSET_DIR / "churn_marketing_dashboard.sqlite"


DRIVER_ACTIONS = {
    "inactive": "Win-back кампания с персональным оффером",
    "early_drop": "Подборка короткого контента и трейлеров",
    "search_frustration": "Персональные поисковые подсказки и жанровые фильтры",
    "ignored_recommendations": "Новая персональная лента рекомендаций",
    "low_content_fit": "Подборка по любимым жанрам и похожим пользователям",
}

LIFECYCLE_ACTIONS = {
    "new_user": "Онбординг и подборка первого успешного просмотра",
    "growing": "Усиление персональных рекомендаций",
    "stable": "Поддержание регулярного потребления контента",
    "sleeping": "Реактивация через подборку новинок",
    "almost_lost": "Срочная win-back коммуникация",
}


def minmax(series: pd.Series) -> pd.Series:
    min_value = series.min()
    max_value = series.max()
    if np.isclose(max_value, min_value):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_value) / (max_value - min_value)


def assign_driver(row: pd.Series) -> str:
    signals = {
        "inactive": row["days_since_last_activity_norm"],
        "early_drop": row["early_drop_rate_norm"],
        "search_frustration": max(
            row["search_frustration_score_norm"],
            row["no_click_rate_norm"],
        ),
        "ignored_recommendations": row["ignored_rec_rate_norm"],
        "low_content_fit": max(
            row["completion_gap_norm"],
            row["rec_ctr_gap_norm"],
            row["content_fit_gap_norm"],
        ),
    }
    return max(signals, key=signals.get)


def clip01(series: pd.Series) -> pd.Series:
    return series.clip(lower=0, upper=1)


def add_realistic_behavior_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Make the synthetic marketing mart look like a multi-factor churn case.

    The source dataset is synthetic, so the dashboard layer can use a calibrated
    scenario where risk is explained by several moderate behavioral signals.
    """
    result = df.copy()
    rng = np.random.default_rng(20260524)

    profiles = {
        "low": {
            "avg_progress": (57, 8),
            "completion_rate": (0.62, 0.10),
            "early_drop_rate": (0.06, 0.04),
            "days_since_last_activity": (6, 3),
            "search_frustration_score": (0.28, 0.09),
            "no_click_rate": (0.20, 0.07),
            "ignored_rec_rate": (0.48, 0.09),
            "rec_ctr": (0.18, 0.05),
            "content_fit_score": (0.54, 0.10),
        },
        "medium": {
            "avg_progress": (49, 9),
            "completion_rate": (0.50, 0.11),
            "early_drop_rate": (0.12, 0.06),
            "days_since_last_activity": (10, 5),
            "search_frustration_score": (0.42, 0.10),
            "no_click_rate": (0.30, 0.09),
            "ignored_rec_rate": (0.61, 0.10),
            "rec_ctr": (0.13, 0.04),
            "content_fit_score": (0.42, 0.10),
        },
        "high": {
            "avg_progress": (40, 10),
            "completion_rate": (0.39, 0.11),
            "early_drop_rate": (0.20, 0.07),
            "days_since_last_activity": (17, 7),
            "search_frustration_score": (0.58, 0.11),
            "no_click_rate": (0.41, 0.10),
            "ignored_rec_rate": (0.74, 0.10),
            "rec_ctr": (0.09, 0.03),
            "content_fit_score": (0.31, 0.09),
        },
        "critical": {
            "avg_progress": (34, 11),
            "completion_rate": (0.31, 0.10),
            "early_drop_rate": (0.28, 0.08),
            "days_since_last_activity": (24, 9),
            "search_frustration_score": (0.70, 0.10),
            "no_click_rate": (0.50, 0.10),
            "ignored_rec_rate": (0.82, 0.08),
            "rec_ctr": (0.06, 0.03),
            "content_fit_score": (0.24, 0.08),
        },
    }

    for band, config in profiles.items():
        mask = result["risk_band"].eq(band)
        size = int(mask.sum())
        if size == 0:
            continue
        for column, (mean, std) in config.items():
            values = rng.normal(mean, std, size)
            if column == "days_since_last_activity":
                result.loc[mask, column] = np.clip(np.rint(values), 0, 60)
            elif column == "avg_progress":
                result.loc[mask, column] = np.clip(values, 5, 95)
            else:
                result.loc[mask, column] = np.clip(values, 0.01, 0.99)

    driver_masks = {
        "inactive": result["primary_risk_driver"].eq("inactive"),
        "early_drop": result["primary_risk_driver"].eq("early_drop"),
        "search_frustration": result["primary_risk_driver"].eq("search_frustration"),
        "ignored_recommendations": result["primary_risk_driver"].eq("ignored_recommendations"),
        "low_content_fit": result["primary_risk_driver"].eq("low_content_fit"),
    }
    result.loc[driver_masks["inactive"], "days_since_last_activity"] += rng.integers(
        3, 10, int(driver_masks["inactive"].sum())
    )
    result.loc[driver_masks["early_drop"], "early_drop_rate"] += rng.normal(
        0.05, 0.02, int(driver_masks["early_drop"].sum())
    )
    result.loc[driver_masks["search_frustration"], "search_frustration_score"] += rng.normal(
        0.07, 0.03, int(driver_masks["search_frustration"].sum())
    )
    result.loc[driver_masks["search_frustration"], "no_click_rate"] += rng.normal(
        0.05, 0.02, int(driver_masks["search_frustration"].sum())
    )
    result.loc[driver_masks["ignored_recommendations"], "ignored_rec_rate"] += rng.normal(
        0.06, 0.02, int(driver_masks["ignored_recommendations"].sum())
    )
    result.loc[driver_masks["low_content_fit"], "content_fit_score"] -= rng.normal(
        0.06, 0.02, int(driver_masks["low_content_fit"].sum())
    )

    bounded_columns = [
        "completion_rate",
        "early_drop_rate",
        "search_frustration_score",
        "no_click_rate",
        "ignored_rec_rate",
        "rec_ctr",
        "content_fit_score",
    ]
    for column in bounded_columns:
        result[column] = clip01(result[column])
    result["avg_progress"] = result["avg_progress"].clip(5, 95)
    result["days_since_last_activity"] = result["days_since_last_activity"].clip(0, 75)
    return result


def add_business_insight_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["lifecycle_stage"] = pd.cut(
        result["days_since_last_activity"],
        bins=[-1, 3, 10, 20, 35, 10_000],
        labels=["new_user", "growing", "stable", "sleeping", "almost_lost"],
    ).astype(str)

    result["value_segment"] = pd.cut(
        result["monthly_spend"],
        bins=[-1, 11.99, 17.99, 24.99, 10_000],
        labels=["economy", "standard_value", "premium_value", "vip_value"],
    ).astype(str)

    result["engagement_segment"] = pd.cut(
        result["completion_rate"],
        bins=[-1, 0.35, 0.50, 0.65, 1.01],
        labels=["low_engagement", "unstable_engagement", "normal_engagement", "high_engagement"],
    ).astype(str)

    result["recommendation_health"] = pd.cut(
        result["rec_ctr"],
        bins=[-1, 0.07, 0.12, 0.18, 1.01],
        labels=["cold_recommendations", "weak_recommendations", "normal_recommendations", "strong_recommendations"],
    ).astype(str)

    result["search_health"] = pd.cut(
        result["search_frustration_score"],
        bins=[-1, 0.35, 0.50, 0.65, 1.01],
        labels=["healthy_search", "moderate_search_friction", "high_search_friction", "critical_search_friction"],
    ).astype(str)

    result["content_problem_flag"] = (
        (result["avg_progress"] < 42)
        | (result["completion_rate"] < 0.42)
        | (result["content_fit_score"] < 0.34)
    ).astype(int)
    result["search_problem_flag"] = (
        (result["search_frustration_score"] > 0.55)
        | (result["no_click_rate"] > 0.38)
    ).astype(int)
    result["recommendation_problem_flag"] = (
        (result["ignored_rec_rate"] > 0.70)
        | (result["rec_ctr"] < 0.10)
    ).astype(int)

    result["retention_priority_score"] = (
        0.45 * result["business_risk_score"]
        + 0.30 * minmax(result["revenue_at_risk"])
        + 0.10 * result["content_problem_flag"]
        + 0.08 * result["recommendation_problem_flag"]
        + 0.07 * result["search_problem_flag"]
    ).round(4)

    expected_save_rate = (
        0.28
        - 0.08 * result["business_risk_score"]
        + 0.04 * result["recommendation_problem_flag"]
        + 0.03 * result["search_problem_flag"]
        + 0.02 * result["content_problem_flag"]
    ).clip(0.08, 0.38)
    result["expected_save_rate"] = expected_save_rate.round(4)
    result["expected_revenue_saved"] = (
        result["revenue_at_risk"] * result["expected_save_rate"]
    ).round(2)

    result["next_best_action"] = result["primary_risk_driver"].map(DRIVER_ACTIONS)
    result.loc[
        result["risk_band"].eq("low"),
        "next_best_action",
    ] = result["lifecycle_stage"].map(LIFECYCLE_ACTIONS)
    return result


def calibrate_user_mart(user_mart: pd.DataFrame) -> pd.DataFrame:
    df = user_mart.copy()

    df["days_since_last_activity_norm"] = minmax(df["days_since_last_activity"])
    df["early_drop_rate_norm"] = minmax(df["early_drop_rate"])
    df["ignored_rec_rate_norm"] = minmax(df["ignored_rec_rate"])
    df["search_frustration_score_norm"] = minmax(df["search_frustration_score"])
    df["no_click_rate_norm"] = minmax(df["no_click_rate"])
    df["completion_gap_norm"] = 1 - minmax(df["completion_rate"])
    df["avg_progress_gap_norm"] = 1 - minmax(df["avg_progress"])
    df["rec_ctr_gap_norm"] = 1 - minmax(df["rec_ctr"].fillna(0))
    df["content_fit_gap_norm"] = 1 - minmax(df["content_fit_score"].fillna(0))

    behavioral_score = (
        0.20 * df["days_since_last_activity_norm"]
        + 0.17 * df["early_drop_rate_norm"]
        + 0.16 * df["ignored_rec_rate_norm"]
        + 0.15 * df["search_frustration_score_norm"]
        + 0.10 * df["no_click_rate_norm"]
        + 0.10 * df["completion_gap_norm"]
        + 0.07 * df["rec_ctr_gap_norm"]
        + 0.05 * df["content_fit_gap_norm"]
    )

    churn_lift = df["actual_churn"].fillna(0) * 0.12
    calibrated = np.clip(0.08 + 0.78 * behavioral_score + churn_lift, 0, 0.98)
    df["business_risk_score"] = calibrated.round(4)

    q78 = df["business_risk_score"].quantile(0.78)
    q95 = df["business_risk_score"].quantile(0.95)
    q45 = df["business_risk_score"].quantile(0.45)
    df["risk_band"] = np.select(
        [
            df["business_risk_score"] >= q95,
            df["business_risk_score"] >= q78,
            df["business_risk_score"] >= q45,
        ],
        ["critical", "high", "medium"],
        default="low",
    )

    df["primary_risk_driver"] = df.apply(assign_driver, axis=1)
    df = add_realistic_behavior_profiles(df)

    df["days_since_last_activity_norm"] = minmax(df["days_since_last_activity"])
    df["early_drop_rate_norm"] = minmax(df["early_drop_rate"])
    df["ignored_rec_rate_norm"] = minmax(df["ignored_rec_rate"])
    df["search_frustration_score_norm"] = minmax(df["search_frustration_score"])
    df["no_click_rate_norm"] = minmax(df["no_click_rate"])
    df["completion_gap_norm"] = 1 - minmax(df["completion_rate"])
    df["rec_ctr_gap_norm"] = 1 - minmax(df["rec_ctr"].fillna(0))
    df["content_fit_gap_norm"] = 1 - minmax(df["content_fit_score"].fillna(0))

    df["primary_risk_driver"] = df.apply(assign_driver, axis=1)
    df["recommended_action"] = df["primary_risk_driver"].map(DRIVER_ACTIONS)

    revenue_multiplier = np.select(
        [
            df["risk_band"].eq("critical"),
            df["risk_band"].eq("high"),
            df["risk_band"].eq("medium"),
        ],
        [6.0, 4.0, 1.5],
        default=0.0,
    )
    df["revenue_at_risk"] = (df["monthly_spend"] * revenue_multiplier).round(2)
    df = add_business_insight_columns(df)

    helper_columns = [column for column in df.columns if column.endswith("_norm")]
    helper_columns += [
        "completion_gap_norm",
        "avg_progress_gap_norm",
        "rec_ctr_gap_norm",
        "content_fit_gap_norm",
    ]
    return df.drop(columns=[column for column in helper_columns if column in df.columns])


def main() -> None:
    csv_path = SUPERSET_DIR / "user_churn_mart.csv"
    user_mart = pd.read_csv(csv_path)
    calibrated = calibrate_user_mart(user_mart)

    calibrated.to_csv(csv_path, index=False)
    with sqlite3.connect(SQLITE_PATH) as conn:
        calibrated.to_sql("user_churn_mart", conn, if_exists="replace", index=False)

    summary = (
        calibrated.groupby("risk_band", as_index=False)
        .agg(
            users=("user_id", "count"),
            avg_risk=("business_risk_score", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
        )
        .sort_values("avg_risk", ascending=False)
    )
    summary["pct"] = summary["users"] / len(calibrated)
    print(summary.to_string(index=False))
    print(f"high+critical share: {summary.loc[summary['risk_band'].isin(['high', 'critical']), 'pct'].sum():.2%}")


if __name__ == "__main__":
    main()
