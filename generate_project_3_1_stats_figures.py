from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA = Path(__file__).parent / "generated"
OUT = DATA / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(path)


def style(ax):
    ax.grid(True, axis="y", color="#E6E6E6", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)


def main():
    users = pd.read_csv(DATA / "users.csv")
    watch = pd.read_csv(DATA / "watch_history.csv")
    search = pd.read_csv(DATA / "search_logs.csv")
    rec = pd.read_csv(DATA / "recommendation_logs.csv")
    reviews = pd.read_csv(DATA / "reviews.csv")
    movies = pd.read_csv(DATA / "movies.csv")

    users["churn"] = users["churn"].astype(int)
    churn_map = users.set_index("user_id")["churn"]

    watch = watch.merge(users[["user_id", "churn"]], on="user_id", how="left")
    search = search.merge(users[["user_id", "churn"]], on="user_id", how="left")
    rec = rec.merge(users[["user_id", "churn"]], on="user_id", how="left")

    # 3.0. Data cleaning diagnostics: missing values and watch outliers.
    watch_duration = watch["watch_duration_minutes"].dropna()
    progress = watch["progress_percentage"].dropna()
    q1_d, q3_d = watch_duration.quantile(0.25), watch_duration.quantile(0.75)
    iqr_d = q3_d - q1_d
    duration_low, duration_high = q1_d - 3 * iqr_d, q3_d + 3 * iqr_d
    q1_p, q3_p = progress.quantile(0.25), progress.quantile(0.75)
    iqr_p = q3_p - q1_p
    progress_low, progress_high = q1_p - 3 * iqr_p, q3_p + 3 * iqr_p

    missing = pd.concat([
        users[["age", "monthly_spend", "household_size"]].isna().mean(),
        watch[["watch_duration_minutes", "progress_percentage", "user_rating"]].isna().mean(),
        search[["clicked_result_position", "results_returned", "search_duration_seconds"]].isna().mean(),
        reviews[["rating", "sentiment_score", "helpful_votes", "total_votes"]].isna().mean(),
    ]).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7))
    fig.suptitle("Диагностика качества данных перед очисткой", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.barh(missing.index, missing.values, color="#F4B183")
    ax.set_title("Доля пропусков", fontweight="bold")
    ax.set_xlabel("Доля")
    ax.set_xlim(0, max(0.05, missing.max() * 1.2))
    style(ax)

    ax = axes[1]
    ax.hist(watch_duration.clip(0, watch_duration.quantile(0.995)), bins=35, color="#5B9BD5", edgecolor="#FFFFFF")
    ax.axvline(duration_high, color="#C00000", linestyle="--", linewidth=1.5, label="верхняя IQR-граница")
    ax.set_title("Длительность просмотра", fontweight="bold")
    ax.set_xlabel("Минуты")
    ax.legend(fontsize=8)
    style(ax)

    ax = axes[2]
    ax.hist(progress.clip(0, 100), bins=25, color="#70AD47", edgecolor="#FFFFFF")
    ax.axvline(max(0, progress_low), color="#C00000", linestyle="--", linewidth=1.5, label="IQR-граница")
    ax.axvline(min(100, progress_high), color="#C00000", linestyle="--", linewidth=1.5)
    ax.set_title("Прогресс просмотра", fontweight="bold")
    ax.set_xlabel("Процент")
    ax.legend(fontsize=8)
    style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save(fig, "fig_3_0_data_cleaning_diagnostics.png")

    # 3.1. Distribution of user profile features.
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.suptitle("Распределение профильных признаков пользователей", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(users["age"].dropna(), bins=24, color="#70AD47", edgecolor="#FFFFFF")
    ax.set_title("Возраст пользователей", fontweight="bold")
    ax.set_xlabel("Возраст")
    ax.set_ylabel("Количество")
    style(ax)

    ax = axes[0, 1]
    ax.hist(users["monthly_spend"].dropna(), bins=24, color="#5B9BD5", edgecolor="#FFFFFF")
    ax.set_title("Ежемесячные расходы", fontweight="bold")
    ax.set_xlabel("Расходы, $")
    ax.set_ylabel("Количество")
    style(ax)

    ax = axes[1, 0]
    plan_counts = users["subscription_plan"].value_counts().sort_values(ascending=True)
    ax.barh(plan_counts.index, plan_counts.values, color="#FFC000")
    ax.set_title("Тарифные планы", fontweight="bold")
    ax.set_xlabel("Количество пользователей")
    style(ax)

    ax = axes[1, 1]
    device_counts = users["primary_device"].value_counts().sort_values(ascending=True)
    ax.barh(device_counts.index, device_counts.values, color="#ED7D31")
    ax.set_title("Основные устройства", fontweight="bold")
    ax.set_xlabel("Количество пользователей")
    style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "fig_3_1_user_profile_distributions.png")

    # 3.2. Watch behavior distributions.
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.suptitle("Распределения просмотровых признаков", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(watch["watch_duration_minutes"].dropna().clip(0, 250), bins=35, color="#5B9BD5", edgecolor="#FFFFFF")
    ax.set_title("Длительность просмотра", fontweight="bold")
    ax.set_xlabel("Минуты")
    ax.set_ylabel("Количество сессий")
    style(ax)

    ax = axes[0, 1]
    ax.hist(watch["progress_percentage"].dropna().clip(0, 100), bins=25, color="#70AD47", edgecolor="#FFFFFF")
    ax.set_title("Прогресс просмотра", fontweight="bold")
    ax.set_xlabel("Процент просмотра")
    ax.set_ylabel("Количество сессий")
    style(ax)

    ax = axes[1, 0]
    action_counts = watch["action"].value_counts().sort_values(ascending=True)
    ax.barh(action_counts.index, action_counts.values, color="#A9D18E")
    ax.set_title("Действия в конце сессии", fontweight="bold")
    ax.set_xlabel("Количество сессий")
    style(ax)

    ax = axes[1, 1]
    quality_counts = watch["quality"].value_counts().sort_values(ascending=True)
    ax.barh(quality_counts.index, quality_counts.values, color="#9DC3E6")
    ax.set_title("Качество воспроизведения", fontweight="bold")
    ax.set_xlabel("Количество сессий")
    style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "fig_3_2_watch_feature_distributions.png")

    # 3.3. Search and recommendation distributions.
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.suptitle("Поисковые события и взаимодействие с рекомендациями", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(search["results_returned"].dropna(), bins=25, color="#5B9BD5", edgecolor="#FFFFFF")
    ax.set_title("Количество результатов поиска", fontweight="bold")
    ax.set_xlabel("Найденные результаты")
    ax.set_ylabel("Количество поисков")
    style(ax)

    ax = axes[0, 1]
    no_click = search["clicked_result_position"].isna().mean()
    clicked = 1 - no_click
    ax.bar(["без клика", "с кликом"], [no_click, clicked], color=["#F4CCCC", "#D9EAD3"])
    ax.set_ylim(0, 1)
    ax.set_title("Доля поисков с кликом и без клика", fontweight="bold")
    ax.set_ylabel("Доля")
    style(ax)

    ax = axes[1, 0]
    rec_type = rec["recommendation_type"].value_counts().sort_values(ascending=True)
    ax.barh(rec_type.index, rec_type.values, color="#FFC000")
    ax.set_title("Типы рекомендаций", fontweight="bold")
    ax.set_xlabel("Количество показов")
    style(ax)

    ax = axes[1, 1]
    ctr_by_type = rec.groupby("recommendation_type")["was_clicked"].mean().sort_values()
    ax.barh(ctr_by_type.index, ctr_by_type.values, color="#70AD47")
    ax.set_title("CTR по типам рекомендаций", fontweight="bold")
    ax.set_xlabel("CTR")
    ax.set_xlim(0, max(0.05, ctr_by_type.max() * 1.2))
    style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "fig_3_3_search_recommendation_distributions.png")

    # 3.4. Event sequence lengths.
    event_counts = (
        pd.concat([
            watch[["user_id"]].assign(event_type="watch"),
            search[["user_id"]].assign(event_type="search"),
            rec[["user_id"]].assign(event_type="rec"),
            reviews[["user_id"]].assign(event_type="review"),
        ])
        .groupby("user_id")
        .size()
        .rename("events")
        .reset_index()
    )
    event_counts["churn"] = event_counts["user_id"].map(churn_map)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle("Распределение длины пользовательских последовательностей", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.hist(event_counts["events"], bins=35, color="#5B9BD5", edgecolor="#FFFFFF")
    ax.axvline(event_counts["events"].median(), color="#C00000", linestyle="--", linewidth=1.5, label="медиана")
    ax.set_title("Количество событий на пользователя", fontweight="bold")
    ax.set_xlabel("Число событий")
    ax.set_ylabel("Количество пользователей")
    ax.legend(fontsize=8.5)
    style(ax)

    ax = axes[1]
    data = [
        event_counts.loc[event_counts["churn"] == 0, "events"],
        event_counts.loc[event_counts["churn"] == 1, "events"],
    ]
    ax.boxplot(data, labels=["активные", "отток"], patch_artist=True,
               boxprops=dict(facecolor="#D9EAF7", color="#333333"),
               medianprops=dict(color="#C00000", linewidth=1.5))
    ax.set_title("Длина последовательности по классам", fontweight="bold")
    ax.set_ylabel("Число событий")
    style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save(fig, "fig_3_4_sequence_length_distribution.png")

    # 3.5. Missing values and ratings/content.
    missing = pd.concat([
        watch[["watch_duration_minutes", "progress_percentage", "user_rating"]].isna().mean().rename("watch"),
        search[["clicked_result_position", "results_returned", "search_duration_seconds"]].isna().mean().rename("search"),
        reviews[["rating", "sentiment_score", "helpful_votes", "total_votes"]].isna().mean().rename("reviews"),
    ], axis=0).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.suptitle("Контроль качества данных и распределение пользовательских оценок", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.barh(missing.index, missing.values, color="#F4B183")
    ax.set_title("Доля пропусков в отдельных признаках", fontweight="bold")
    ax.set_xlabel("Доля пропусков")
    ax.set_xlim(0, max(0.05, missing.max() * 1.2))
    style(ax)

    ax = axes[1]
    rating_counts = reviews["rating"].value_counts().sort_index()
    ax.bar(rating_counts.index.astype(str), rating_counts.values, color="#70AD47")
    ax.set_title("Распределение оценок в отзывах", fontweight="bold")
    ax.set_xlabel("Оценка")
    ax.set_ylabel("Количество отзывов")
    style(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save(fig, "fig_3_5_missing_values_and_reviews.png")

    # 3.6. Feature correlation with churn, using a compact tabular feature set.
    watch_user = watch.assign(
        completed=(watch["action"] == "completed").astype(int),
        stopped=(watch["action"] == "stopped").astype(int),
        early_drop=((watch["progress_percentage"] < 20) & (watch["action"] == "stopped")).astype(int),
    ).groupby("user_id").agg(
        total_sessions=("session_id", "count"),
        avg_watch_time=("watch_duration_minutes", "mean"),
        avg_progress=("progress_percentage", "mean"),
        completion_rate=("completed", "mean"),
        stop_rate=("stopped", "mean"),
        early_drop_rate=("early_drop", "mean"),
        unique_movies_watched=("movie_id", pd.Series.nunique),
    )
    search_user = search.assign(
        no_click=search["clicked_result_position"].isna().astype(int),
        had_typo=search["had_typo"].fillna(False).astype(int),
    ).groupby("user_id").agg(
        total_searches=("search_id", "count"),
        no_click_rate=("no_click", "mean"),
        typo_rate=("had_typo", "mean"),
        avg_search_duration=("search_duration_seconds", "mean"),
    )
    rec_user = rec.assign(was_clicked=rec["was_clicked"].fillna(False).astype(int)).groupby("user_id").agg(
        total_recs=("recommendation_id", "count"),
        rec_ctr=("was_clicked", "mean"),
        avg_rec_score=("recommendation_score", "mean"),
    )
    review_user = reviews.groupby("user_id").agg(
        total_reviews=("review_id", "count"),
        avg_rating=("rating", "mean"),
        avg_sentiment_score=("sentiment_score", "mean"),
    )
    feat = users.set_index("user_id")[["churn", "age", "monthly_spend", "household_size"]]
    feat = feat.join([watch_user, search_user, rec_user, review_user]).fillna(0)
    corr = feat.corr(numeric_only=True)["churn"].drop("churn").sort_values(key=lambda s: s.abs(), ascending=False).head(14)

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    colors = ["#70AD47" if v >= 0 else "#5B9BD5" for v in corr.values]
    ax.barh(corr.index[::-1], corr.values[::-1], color=colors[::-1])
    ax.axvline(0, color="#333333", linewidth=1.0)
    ax.set_title("Признаки с наибольшей связью с целевой переменной churn", fontsize=14, fontweight="bold")
    ax.set_xlabel("Коэффициент корреляции")
    style(ax)
    save(fig, "fig_3_6_top_feature_correlations.png")

    summary = pd.DataFrame({
        "metric": [
            "users",
            "movies",
            "watch_sessions",
            "search_events",
            "recommendation_events",
            "reviews",
            "churn_rate",
            "median_events_per_user",
            "mean_events_per_user",
            "search_no_click_rate",
            "recommendation_ctr",
        ],
        "value": [
            len(users),
            len(movies),
            len(watch),
            len(search),
            len(rec),
            len(reviews),
            round(users["churn"].mean(), 4),
            round(event_counts["events"].median(), 2),
            round(event_counts["events"].mean(), 2),
            round(search["clicked_result_position"].isna().mean(), 4),
            round(rec["was_clicked"].mean(), 4),
        ],
    })
    summary.to_csv(OUT / "project_3_1_descriptive_summary.csv", index=False)
    print(OUT / "project_3_1_descriptive_summary.csv")


if __name__ == "__main__":
    main()
