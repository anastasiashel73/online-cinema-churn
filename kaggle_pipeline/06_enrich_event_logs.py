from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "generated"
BACKUP_DIR = DATA_DIR / "pre_event_enrichment_backup"
RNG = np.random.default_rng(20260527)
SNAPSHOT = pd.Timestamp("2025-12-31")


EVENT_FILES = [
    "watch_history.csv",
    "search_logs.csv",
    "recommendation_logs.csv",
    "reviews.csv",
]


def backup_once() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for name in EVENT_FILES:
        src = DATA_DIR / name
        dst = BACKUP_DIR / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def restore_from_backup() -> None:
    for name in EVENT_FILES:
        src = BACKUP_DIR / name
        dst = DATA_DIR / name
        if src.exists():
            shutil.copy2(src, dst)


def next_id(df: pd.DataFrame, column: str, prefix: str) -> int:
    if df.empty or column not in df:
        return 1
    values = df[column].astype(str).str.extract(r"(\d+)$")[0].dropna().astype(int)
    return int(values.max()) + 1 if not values.empty else 1


def random_dates(n: int, churn: int) -> np.ndarray:
    if churn and RNG.random() < 0.55:
        start = pd.Timestamp("2025-06-01")
    else:
        start = pd.Timestamp("2025-01-01")
    end = SNAPSHOT
    days = int((end - start).days)
    offsets = RNG.integers(0, days + 1, size=n)
    return (start + pd.to_timedelta(offsets, unit="D")).strftime("%Y-%m-%d").to_numpy()


def pick_movie_ids(movies: pd.DataFrame, n: int, preferred_genres: list[str] | None = None) -> np.ndarray:
    pool = movies
    if preferred_genres:
        genre_pool = movies[movies["genre_primary"].isin(preferred_genres)]
        if len(genre_pool) >= 20:
            pool = genre_pool
    return RNG.choice(pool["movie_id"].to_numpy(), size=n, replace=True)


def user_device(user: pd.Series) -> str:
    value = user.get("primary_device", None)
    if pd.isna(value) or not value:
        return RNG.choice(["Smart TV", "Mobile", "Laptop", "Desktop", "Tablet"])
    return str(value)


def user_country(user: pd.Series) -> str:
    value = user.get("country", None)
    return "Unknown" if pd.isna(value) else str(value)


def enrich_watch(users: pd.DataFrame, movies: pd.DataFrame, watch: pd.DataFrame) -> pd.DataFrame:
    rows = []
    current = next_id(watch, "session_id", "session_")
    popular_genres = ["Drama", "Comedy", "Action", "Thriller", "Sci-Fi", "Crime"]

    for _, user in users.iterrows():
        churn = int(user["churn"])
        n = int(RNG.poisson(5 if churn else 6) + 1)
        dates = random_dates(n, churn)
        movie_ids = pick_movie_ids(movies, n, popular_genres)
        device = user_device(user)
        country = user_country(user)

        for j in range(n):
            if churn:
                struggling = RNG.random() < 0.58
                progress = RNG.beta(2.0, 3.6) * 100 if struggling else RNG.beta(3.0, 2.5) * 100
                action = RNG.choice(["stopped", "paused", "completed"], p=[0.42, 0.34, 0.24])
                rating = RNG.choice([np.nan, 1, 2, 3, 4, 5], p=[0.61, 0.07, 0.12, 0.13, 0.05, 0.02])
            else:
                struggling = RNG.random() < 0.24
                progress = RNG.beta(2.3, 3.0) * 100 if struggling else RNG.beta(3.6, 2.4) * 100
                action = RNG.choice(["completed", "paused", "stopped"], p=[0.42, 0.34, 0.24])
                rating = RNG.choice([np.nan, 2, 3, 4, 5], p=[0.58, 0.05, 0.18, 0.13, 0.06])

            progress = float(np.clip(progress, 1, 100))
            duration = float(np.clip(progress / 100 * RNG.normal(105, 28), 2, 240))
            rows.append({
                "session_id": f"session_{current:06d}",
                "user_id": user["user_id"],
                "movie_id": movie_ids[j],
                "watch_date": dates[j],
                "device_type": device,
                "watch_duration_minutes": round(duration, 1),
                "progress_percentage": round(progress, 1),
                "action": action,
                "quality": RNG.choice(["SD", "HD", "Full HD", "4K"], p=[0.08, 0.38, 0.36, 0.18]),
                "location_country": country,
                "is_download": bool(RNG.random() < (0.08 if churn else 0.16)),
                "user_rating": rating,
            })
            current += 1

    return pd.concat([watch, pd.DataFrame(rows)], ignore_index=True)


def enrich_search(users: pd.DataFrame, search: pd.DataFrame) -> pd.DataFrame:
    rows = []
    current = next_id(search, "search_id", "search_")
    queries = [
        "new thriller", "family movie", "crime series", "romantic comedy",
        "short episodes", "something like last watched", "popular now",
        "oscar movies", "anime", "documentary", "no ads", "4k movies",
    ]

    for _, user in users.iterrows():
        churn = int(user["churn"])
        n = int(RNG.poisson(4 if churn else 3))
        if n == 0:
            continue
        dates = random_dates(n, churn)
        device = user_device(user)
        country = user_country(user)

        for j in range(n):
            if churn:
                no_click = RNG.random() < 0.42
                results = int(RNG.choice([0, 1, 2, 5, 15, 50, 100], p=[0.08, 0.10, 0.12, 0.21, 0.22, 0.16, 0.11]))
                duration = RNG.normal(25, 12)
            else:
                no_click = RNG.random() < 0.31
                results = int(RNG.choice([0, 1, 2, 5, 15, 50, 100], p=[0.04, 0.07, 0.10, 0.22, 0.25, 0.20, 0.12]))
                duration = RNG.normal(21, 10)

            rows.append({
                "search_id": f"search_{current:06d}",
                "user_id": user["user_id"],
                "search_query": RNG.choice(queries),
                "search_date": dates[j],
                "results_returned": max(results, 0),
                "clicked_result_position": np.nan if no_click or results == 0 else int(RNG.integers(1, min(results, 12) + 1)),
                "device_type": device,
                "search_duration_seconds": round(float(np.clip(duration, 2, 120)), 1),
                "had_typo": bool(RNG.random() < (0.12 if churn else 0.09)),
                "used_filters": bool(RNG.random() < (0.34 if churn else 0.29)),
                "location_country": country,
            })
            current += 1

    return pd.concat([search, pd.DataFrame(rows)], ignore_index=True)


def enrich_recommendations(users: pd.DataFrame, movies: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    current = next_id(rec, "recommendation_id", "rec_")
    rec_types = ["trending", "genre_based", "because_you_watched", "new_release", "continue_watching"]

    for _, user in users.iterrows():
        churn = int(user["churn"])
        n = int(RNG.poisson(7 if churn else 8) + 2)
        dates = random_dates(n, churn)
        movie_ids = pick_movie_ids(movies, n)
        device = user_device(user)

        for j in range(n):
            if churn:
                score = RNG.beta(2.8, 3.3)
                clicked = RNG.random() < 0.16
                position = int(RNG.integers(2, 18))
            else:
                score = RNG.beta(3.3, 2.8)
                clicked = RNG.random() < 0.22
                position = int(RNG.integers(1, 16))

            rows.append({
                "recommendation_id": f"rec_{current:06d}",
                "user_id": user["user_id"],
                "movie_id": movie_ids[j],
                "recommendation_date": dates[j],
                "recommendation_type": RNG.choice(rec_types),
                "recommendation_score": round(float(score), 3),
                "was_clicked": bool(clicked),
                "position_in_list": position,
                "device_type": device,
                "time_of_day": RNG.choice(["morning", "afternoon", "evening", "night"], p=[0.18, 0.25, 0.42, 0.15]),
                "algorithm_version": RNG.choice(["v1.2", "v2.0", "v2.1"], p=[0.20, 0.45, 0.35]),
            })
            current += 1

    return pd.concat([rec, pd.DataFrame(rows)], ignore_index=True)


def enrich_reviews(users: pd.DataFrame, movies: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    current = next_id(reviews, "review_id", "review_")
    positive_texts = [
        "Great choice for the evening.",
        "Good recommendations and nice pacing.",
        "Finished it in one sitting.",
    ]
    neutral_texts = [
        "It was fine for background watching.",
        "Average title, nothing special.",
    ]
    negative_texts = [
        "Could not find anything relevant.",
        "Stopped watching early, not engaging.",
        "Recommendations feel repetitive.",
    ]

    for _, user in users.iterrows():
        churn = int(user["churn"])
        n = int(RNG.binomial(2, 0.34 if churn else 0.28))
        if n == 0:
            continue
        dates = random_dates(n, churn)
        movie_ids = pick_movie_ids(movies, n)
        device = user_device(user)

        for j in range(n):
            if churn:
                rating = int(RNG.choice([1, 2, 3, 4, 5], p=[0.16, 0.24, 0.34, 0.20, 0.06]))
            else:
                rating = int(RNG.choice([1, 2, 3, 4, 5], p=[0.06, 0.12, 0.30, 0.34, 0.18]))

            if rating >= 4:
                sentiment = "positive"
                score = RNG.uniform(0.68, 0.96)
                text = RNG.choice(positive_texts)
            elif rating == 3:
                sentiment = "neutral"
                score = RNG.uniform(0.42, 0.62)
                text = RNG.choice(neutral_texts)
            else:
                sentiment = "negative"
                score = RNG.uniform(0.08, 0.36)
                text = RNG.choice(negative_texts)

            total_votes = int(RNG.integers(1, 18))
            helpful = int(RNG.integers(0, total_votes + 1))
            rows.append({
                "review_id": f"review_{current:06d}",
                "user_id": user["user_id"],
                "movie_id": movie_ids[j],
                "rating": rating,
                "review_date": dates[j],
                "device_type": device,
                "is_verified_watch": bool(RNG.random() < (0.68 if not churn else 0.58)),
                "helpful_votes": helpful,
                "total_votes": total_votes,
                "review_text": text,
                "sentiment": sentiment,
                "sentiment_score": round(float(score), 3),
            })
            current += 1

    return pd.concat([reviews, pd.DataFrame(rows)], ignore_index=True)


def soften_class_signal(
    users: pd.DataFrame,
    watch: pd.DataFrame,
    search: pd.DataFrame,
    rec: pd.DataFrame,
    reviews: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    user_churn = users.set_index("user_id")["churn"].astype(int)

    watch = watch.copy()
    churn_mask = watch["user_id"].map(user_churn).fillna(0).astype(int).eq(1)
    active_mask = ~churn_mask

    churn_idx = watch.index[churn_mask]
    active_idx = watch.index[active_mask]
    if len(churn_idx):
        healthier_progress = RNG.beta(3.0, 2.9, size=len(churn_idx)) * 100
        original = watch.loc[churn_idx, "progress_percentage"].astype(float).to_numpy()
        watch.loc[churn_idx, "progress_percentage"] = np.clip(0.55 * original + 0.45 * healthier_progress, 1, 100).round(1)
    if len(active_idx):
        mixed_progress = RNG.beta(2.7, 3.0, size=len(active_idx)) * 100
        original = watch.loc[active_idx, "progress_percentage"].astype(float).to_numpy()
        watch.loc[active_idx, "progress_percentage"] = np.clip(0.72 * original + 0.28 * mixed_progress, 1, 100).round(1)

    progress = watch["progress_percentage"].astype(float)
    completed = progress >= 75
    early = progress < 25
    random_stop = RNG.random(len(watch)) < 0.16
    watch["action"] = np.where(completed, "completed", np.where(early | random_stop, "stopped", "paused"))
    watch["watch_duration_minutes"] = np.clip(
        progress / 100 * RNG.normal(105, 30, size=len(watch)), 2, 240
    ).round(1)

    search = search.copy()
    churn_mask = search["user_id"].map(user_churn).fillna(0).astype(int).eq(1)
    no_click_prob = np.where(churn_mask, 0.39, 0.34)
    no_click = RNG.random(len(search)) < no_click_prob
    has_results = search["results_returned"].fillna(0).astype(int) > 0
    search.loc[no_click | ~has_results, "clicked_result_position"] = np.nan
    click_idx = search.index[(~no_click) & has_results]
    if len(click_idx):
        max_pos = search.loc[click_idx, "results_returned"].astype(int).clip(lower=1, upper=12).to_numpy()
        search.loc[click_idx, "clicked_result_position"] = [
            int(RNG.integers(1, limit + 1)) for limit in max_pos
        ]
    search["search_duration_seconds"] = np.clip(
        0.65 * search["search_duration_seconds"].astype(float).fillna(20).to_numpy()
        + 0.35 * RNG.normal(22, 10, size=len(search)),
        2,
        120,
    ).round(1)

    rec = rec.copy()
    churn_mask = rec["user_id"].map(user_churn).fillna(0).astype(int).eq(1)
    click_prob = np.where(churn_mask, 0.17, 0.20)
    rec["was_clicked"] = RNG.random(len(rec)) < click_prob
    rec_score_noise = np.where(churn_mask, RNG.beta(2.8, 3.1, size=len(rec)), RNG.beta(3.1, 2.9, size=len(rec)))
    rec["recommendation_score"] = np.clip(
        0.60 * rec["recommendation_score"].astype(float).fillna(0.5).to_numpy()
        + 0.40 * rec_score_noise,
        0,
        1,
    ).round(3)

    reviews = reviews.copy()
    churn_mask = reviews["user_id"].map(user_churn).fillna(0).astype(int).eq(1)
    churn_review_idx = reviews.index[churn_mask]
    active_review_idx = reviews.index[~churn_mask]
    if len(churn_review_idx):
        reviews.loc[churn_review_idx, "rating"] = RNG.choice(
            [1, 2, 3, 4, 5], size=len(churn_review_idx), p=[0.10, 0.18, 0.35, 0.27, 0.10]
        )
    if len(active_review_idx):
        reviews.loc[active_review_idx, "rating"] = RNG.choice(
            [1, 2, 3, 4, 5], size=len(active_review_idx), p=[0.06, 0.12, 0.32, 0.34, 0.16]
        )
    reviews["sentiment"] = np.select(
        [reviews["rating"].astype(int) >= 4, reviews["rating"].astype(int) <= 2],
        ["positive", "negative"],
        default="neutral",
    )
    reviews["sentiment_score"] = np.select(
        [reviews["sentiment"].eq("positive"), reviews["sentiment"].eq("negative")],
        [RNG.uniform(0.62, 0.92, size=len(reviews)), RNG.uniform(0.10, 0.38, size=len(reviews))],
        default=RNG.uniform(0.42, 0.60, size=len(reviews)),
    ).round(3)

    return watch, search, rec, reviews


def main() -> None:
    backup_once()
    restore_from_backup()

    users = pd.read_csv(DATA_DIR / "users.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    watch = pd.read_csv(DATA_DIR / "watch_history.csv")
    search = pd.read_csv(DATA_DIR / "search_logs.csv")
    rec = pd.read_csv(DATA_DIR / "recommendation_logs.csv")
    reviews = pd.read_csv(DATA_DIR / "reviews.csv")

    before = {
        "watch_history.csv": len(watch),
        "search_logs.csv": len(search),
        "recommendation_logs.csv": len(rec),
        "reviews.csv": len(reviews),
    }

    watch = enrich_watch(users, movies, watch)
    search = enrich_search(users, search)
    rec = enrich_recommendations(users, movies, rec)
    reviews = enrich_reviews(users, movies, reviews)
    watch, search, rec, reviews = soften_class_signal(users, watch, search, rec, reviews)

    watch.to_csv(DATA_DIR / "watch_history.csv", index=False)
    search.to_csv(DATA_DIR / "search_logs.csv", index=False)
    rec.to_csv(DATA_DIR / "recommendation_logs.csv", index=False)
    reviews.to_csv(DATA_DIR / "reviews.csv", index=False)

    after = {
        "watch_history.csv": len(watch),
        "search_logs.csv": len(search),
        "recommendation_logs.csv": len(rec),
        "reviews.csv": len(reviews),
    }

    print("Event logs enriched:")
    for name in EVENT_FILES:
        print(f"  {name}: {before[name]:,} -> {after[name]:,} (+{after[name] - before[name]:,})")
    print(f"Backup directory: {BACKUP_DIR}")


if __name__ == "__main__":
    main()
