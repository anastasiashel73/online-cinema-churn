from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


BASE = Path(__file__).parent
DATA = BASE / "generated"
SUPERSET = DATA / "superset"
OUT = DATA / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def fig_erd_schema():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    tables = {
        "users": {
            "xy": (0.6, 4.1),
            "fields": [
                "PK user_id",
                "age, gender, country",
                "subscription_plan",
                "monthly_spend",
                "primary_device",
                "churn",
            ],
            "color": "#DCECC9",
        },
        "movies": {
            "xy": (0.6, 0.8),
            "fields": [
                "PK movie_id",
                "title",
                "content_type",
                "genre_primary",
                "release_year",
                "imdb_rating",
            ],
            "color": "#F2E5C4",
        },
        "watch_history": {
            "xy": (4.4, 4.6),
            "fields": [
                "PK session_id",
                "FK user_id",
                "FK movie_id",
                "watch_date",
                "progress_percentage",
                "action",
            ],
            "color": "#D9E8FB",
        },
        "search_logs": {
            "xy": (8.2, 4.6),
            "fields": [
                "PK search_id",
                "FK user_id",
                "search_query",
                "results_returned",
                "clicked_result_position",
                "had_typo",
            ],
            "color": "#E8DDF4",
        },
        "recommendation_logs": {
            "xy": (4.4, 1.35),
            "fields": [
                "PK recommendation_id",
                "FK user_id",
                "FK movie_id",
                "recommendation_type",
                "recommendation_score",
                "was_clicked",
            ],
            "color": "#F5D6D6",
        },
        "reviews": {
            "xy": (8.2, 1.35),
            "fields": [
                "PK review_id",
                "FK user_id",
                "FK movie_id",
                "rating",
                "sentiment",
                "sentiment_score",
            ],
            "color": "#D8EFEA",
        },
    }

    width, height = 2.8, 1.85
    centers = {}
    for name, spec in tables.items():
        x, y = spec["xy"]
        centers[name] = (x + width / 2, y + height / 2)
        rect = plt.Rectangle(
            (x, y), width, height,
            facecolor=spec["color"],
            edgecolor="#333333",
            linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.add_patch(
            plt.Rectangle(
                (x, y + height - 0.35), width, 0.35,
                facecolor="#333333",
                edgecolor="#333333",
                linewidth=1.2,
            )
        )
        ax.text(
            x + 0.12, y + height - 0.18, name,
            va="center", ha="left", color="white", fontweight="bold", fontsize=10,
        )
        for i, field in enumerate(spec["fields"]):
            ax.text(
                x + 0.12, y + height - 0.55 - i * 0.22,
                field, va="center", ha="left", fontsize=8.3, color="#222222",
            )

    def connect(src, dst, label, y_shift=0):
        x1, y1 = centers[src]
        x2, y2 = centers[dst]
        ax.annotate(
            "",
            xy=(x2, y2 + y_shift),
            xytext=(x1, y1 + y_shift),
            arrowprops=dict(
                arrowstyle="-",
                color="#555555",
                linewidth=1.4,
                shrinkA=26,
                shrinkB=26,
                connectionstyle="arc3,rad=0.0",
            ),
        )
        ax.text(
            (x1 + x2) / 2,
            (y1 + y2) / 2 + y_shift + 0.12,
            label,
            fontsize=8,
            color="#333333",
            ha="center",
            va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5),
        )

    connect("users", "watch_history", "1:N по user_id", 0.12)
    connect("users", "search_logs", "1:N по user_id", 0.2)
    connect("users", "recommendation_logs", "1:N по user_id", -0.12)
    connect("users", "reviews", "1:N по user_id", -0.2)
    connect("movies", "watch_history", "1:N по movie_id", -0.12)
    connect("movies", "recommendation_logs", "1:N по movie_id", 0.1)
    connect("movies", "reviews", "1:N по movie_id", -0.1)

    ax.text(
        6, 6.65,
        "ERD-схема датасета онлайн-кинотеатра",
        ha="center", va="center", fontsize=14, fontweight="bold",
    )
    ax.text(
        6, 0.25,
        "PK – первичный ключ; FK – внешний ключ; основные связи строятся вокруг пользовательских событий и каталога контента",
        ha="center", va="center", fontsize=9, color="#444444",
    )
    save(fig, "fig_00_erd_schema.png")


def fig_dataset_size():
    stats = pd.read_json(DATA / "dataset_stats.json", typ="series")
    counts = pd.Series({
        "Пользователи": stats["n_users"],
        "Контент": stats["n_movies"],
        "Просмотры": stats["n_watch"],
        "Поиски": stats["n_search"],
        "Рекомендации": stats["n_rec"],
        "Отзывы": stats["n_reviews"],
    }).sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    counts.plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Размерность датасета онлайн-кинотеатра")
    ax.set_xlabel("Количество записей")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    for i, value in enumerate(counts):
        ax.text(value, i, f" {int(value):,}".replace(",", " "), va="center")
    save(fig, "fig_01_dataset_size.png")


def fig_churn_distribution():
    users = pd.read_csv(DATA / "users.csv")
    churn = users["churn"].value_counts().sort_index()
    churn.index = ["Активные", "Отток"]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = ["#55A868", "#C44E52"]
    bars = ax.bar(churn.index, churn.values, color=colors)
    ax.set_title("Распределение пользователей по целевой переменной")
    ax.set_ylabel("Количество пользователей")
    ax.grid(axis="y", alpha=0.25)
    total = churn.sum()
    for bar, value in zip(bars, churn.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value} ({value / total:.1%})",
            ha="center",
            va="bottom",
        )
    save(fig, "fig_02_churn_distribution.png")


def fig_behavior_active_churn():
    insights = pd.read_csv(SUPERSET / "behavior_insights.csv")
    selected = [
        "avg_progress",
        "completion_rate",
        "early_drop_rate",
        "content_fit_score",
        "rec_ctr",
        "ignored_rec_rate",
        "no_click_rate",
        "search_frustration_score",
    ]
    df = insights[insights["metric"].isin(selected)].copy()
    df["metric_ru"] = df["metric"].map({
        "avg_progress": "Средний прогресс",
        "completion_rate": "Доля завершений",
        "early_drop_rate": "Ранние остановки",
        "content_fit_score": "Соответствие контента",
        "rec_ctr": "CTR рекомендаций",
        "ignored_rec_rate": "Игнор рекомендаций",
        "no_click_rate": "Поиски без клика",
        "search_frustration_score": "Фрустрация поиска",
    })
    df = df.set_index("metric_ru")[["active_mean", "churned_mean"]]
    df.columns = ["Активные", "Отток"]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    df.plot(kind="bar", ax=ax, color=["#4C72B0", "#C44E52"])
    ax.set_title("Сравнение поведенческих метрик активных пользователей и пользователей с оттоком")
    ax.set_ylabel("Среднее значение метрики")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="")
    save(fig, "fig_03_behavior_active_vs_churn.png")


def fig_risk_bands():
    mart = pd.read_csv(SUPERSET / "user_churn_mart.csv")
    order = ["low", "medium", "high", "critical"]
    grouped = mart.groupby("risk_band").agg(
        users=("user_id", "count"),
        churn_rate=("actual_churn", "mean"),
    ).reindex(order).fillna(0)

    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax2 = ax1.twinx()
    ax1.bar(grouped.index, grouped["users"], color="#4C72B0", alpha=0.82)
    ax2.plot(grouped.index, grouped["churn_rate"], color="#C44E52", marker="o", linewidth=2.5)
    ax1.set_title("Сегменты риска и фактическая доля оттока")
    ax1.set_ylabel("Количество пользователей")
    ax2.set_ylabel("Доля оттока")
    ax2.set_ylim(0, 1.05)
    ax1.grid(axis="y", alpha=0.25)
    for x, y in enumerate(grouped["churn_rate"]):
        ax2.text(x, y + 0.03, f"{y:.1%}", color="#C44E52", ha="center")
    save(fig, "fig_04_risk_bands.png")


def fig_recommendation_ctr():
    rec = pd.read_csv(SUPERSET / "recommendation_performance.csv")
    pivot = rec.pivot_table(
        index="recommendation_type",
        columns="risk_band",
        values="ctr",
        aggfunc="mean",
    )
    columns = [c for c in ["low", "medium", "high", "critical"] if c in pivot.columns]
    pivot = pivot[columns].sort_values(columns[0], ascending=False)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("CTR рекомендаций по типам рекомендаций и сегментам риска")
    ax.set_ylabel("CTR")
    ax.set_xlabel("Тип рекомендации")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Сегмент риска")
    save(fig, "fig_05_recommendation_ctr.png")


def fig_content_genres():
    content = pd.read_csv(SUPERSET / "content_performance.csv")
    genre = content.groupby("genre_primary").agg(
        sessions=("sessions", "sum"),
        completion_rate=("completion_rate", "mean"),
        exposed_churn_rate=("exposed_churn_rate", "mean"),
    )
    top = genre.sort_values("sessions", ascending=False).head(10).sort_values("completion_rate")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        top["completion_rate"],
        top["exposed_churn_rate"],
        s=top["sessions"] / top["sessions"].max() * 600 + 60,
        color="#8172B3",
        alpha=0.75,
        edgecolor="white",
    )
    for genre_name, row in top.iterrows():
        ax.text(row["completion_rate"], row["exposed_churn_rate"], f" {genre_name}", va="center")
    ax.set_title("Жанры контента: досматриваемость и доля оттока")
    ax.set_xlabel("Средняя доля завершения просмотра")
    ax.set_ylabel("Доля оттока среди пользователей жанра")
    ax.grid(alpha=0.25)
    save(fig, "fig_06_content_genres.png")


def main():
    fig_erd_schema()
    fig_dataset_size()
    fig_churn_distribution()
    fig_behavior_active_churn()
    fig_risk_bands()
    fig_recommendation_ctr()
    fig_content_genres()
    print(f"Wrote VKR figures to {OUT}")


if __name__ == "__main__":
    main()
