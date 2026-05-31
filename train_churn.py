import time
import json
import os
import warnings
import numpy as np
import pandas as pd
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    classification_report, confusion_matrix, precision_recall_curve, roc_curve,
)

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = os.getenv("ENABLE_XGBOOST", "0").strip() == "1"
except Exception:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CB = True
except Exception:
    HAS_CB = False

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
DATA_DIR = Path(__file__).parent / "generated"
SNAPSHOT = pd.Timestamp("2025-12-31")
SEQ_LEN = 20
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
NUM_RUNS = 2
FEATURE_MODE = os.getenv("FEATURE_MODE", "full").strip().lower()

print(f"Device: {DEVICE}")
print(f"  LightGBM: {HAS_LGB}, XGBoost: {HAS_XGB}, CatBoost: {HAS_CB}")

CAT_COLS = [
    "gender", "country", "subscription_plan",
    "primary_device", "favorite_genre",
]
PROFILE_ONLY_CAT_COLS = [
    "gender", "country", "subscription_plan", "primary_device",
]
NUM_COLS = [
    "age", "monthly_spend", "household_size",
    "spend_per_household", "spend_per_day", "subscription_tenure_days",
    "days_since_cancel", "is_manually_cancelled",
    "days_to_deactivation", "is_in_grace_period", "cancel_lead_days",
    "total_sessions", "avg_watch_time", "median_watch_time",
    "std_watch_time", "total_watch_time", "avg_progress",
    "completion_rate", "pause_rate", "stop_rate",
    "download_rate", "unique_movies_watched", "avg_user_rating",
    "sessions_per_day",
    "early_drop_rate", "series_abandon_rate", "binge_ratio",
    "weekend_engagement_ratio", "rewatch_rate", "genre_hop_rate",
    "total_searches", "unique_queries", "avg_results_returned",
    "no_click_rate", "avg_clicked_position", "avg_search_duration",
    "filters_usage_rate", "typo_rate",
    "search_to_watch_ratio", "search_frustration_score",
    "total_recs", "rec_ctr", "avg_rec_score", "avg_rec_position",
    "ignored_rec_rate", "rec_ignore_streak",
    "total_reviews", "avg_rating", "median_rating",
    "positive_review_rate", "negative_review_rate",
    "avg_sentiment_score", "avg_helpful_ratio", "verified_review_rate",
    "genre_diversity", "avg_imdb_watched", "avg_release_year",
    "netflix_original_rate",
    "engagement_score", "satisfaction_score",
    "content_fit_score", "loyalty_index",
]

LEAKAGE_LIKE_AGGREGATES = {
    "avg_progress",
    "completion_rate",
    "stop_rate",
    "avg_user_rating",
    "early_drop_rate",
    "series_abandon_rate",
    "binge_ratio",
    "weekend_engagement_ratio",
    "rewatch_rate",
    "genre_hop_rate",
    "no_click_rate",
    "avg_clicked_position",
    "filters_usage_rate",
    "typo_rate",
    "search_to_watch_ratio",
    "search_frustration_score",
    "rec_ctr",
    "avg_rec_score",
    "avg_rec_position",
    "ignored_rec_rate",
    "rec_ignore_streak",
    "avg_rating",
    "median_rating",
    "positive_review_rate",
    "negative_review_rate",
    "avg_sentiment_score",
    "avg_helpful_ratio",
    "verified_review_rate",
    "genre_diversity",
    "avg_imdb_watched",
    "netflix_original_rate",
    "engagement_score",
    "satisfaction_score",
    "content_fit_score",
    "loyalty_index",
    # Поля жизненного цикла подписки: прямо указывают на уже состоявшийся отток
    # (days_to_deactivation <= 0 == churn=1), поэтому исключаются как leakage.
    # Используются только в аналитических витринах и сегментации.
    "days_to_deactivation",
    "is_manually_cancelled",
    "days_since_cancel",
    "is_in_grace_period",
    "cancel_lead_days",
}

PROFILE_ONLY_NUM_COLS = {
    "age",
    "monthly_spend",
    "household_size",
    "spend_per_household",
    "spend_per_day",
    "subscription_tenure_days",
}


def load_and_prepare():
    print("[1/8] Loading data...")
    users = pd.read_csv(DATA_DIR / "users.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    watch = pd.read_csv(DATA_DIR / "watch_history.csv")
    reviews = pd.read_csv(DATA_DIR / "reviews.csv")
    search = pd.read_csv(DATA_DIR / "search_logs.csv")
    rec = pd.read_csv(DATA_DIR / "recommendation_logs.csv")

    for df, col in [
        (watch, "watch_date"), (search, "search_date"),
        (rec, "recommendation_date"), (reviews, "review_date"),
        (users, "created_at"), (users, "subscription_start_date"),
    ]:
        df[col] = pd.to_datetime(df[col])

    for col in ["subscription_cancel_date", "subscription_deactivation_date"]:
        if col in users.columns:
            users[col] = pd.to_datetime(users[col])

    users["churn"] = (~users["is_active"].fillna(True)).astype(int)
    return users, movies, watch, reviews, search, rec


def data_cleaning(users, watch, search, rec, reviews, movies):
    print("[2/8] Data cleaning...")
    watch = watch.drop_duplicates()
    search = search.drop_duplicates()
    rec = rec.drop_duplicates()
    reviews = reviews.drop_duplicates()

    watch = watch[watch["watch_date"] <= SNAPSHOT]
    search = search[search["search_date"] <= SNAPSHOT]
    rec = rec[rec["recommendation_date"] <= SNAPSHOT]
    reviews = reviews[reviews["review_date"] <= SNAPSHOT]

    for col in ["watch_duration_minutes", "progress_percentage"]:
        if col in watch.columns:
            q1, q3 = watch[col].quantile(0.25), watch[col].quantile(0.75)
            iqr = q3 - q1
            mask = (watch[col] >= q1 - 3.0 * iqr) & (watch[col] <= q3 + 3.0 * iqr)
            watch.loc[~mask, col] = np.nan

    users["age"] = users["age"].fillna(users["age"].median()).clip(10, 100)
    users["monthly_spend"] = users["monthly_spend"].fillna(users["monthly_spend"].median())
    users.loc[users["monthly_spend"] > users["monthly_spend"].quantile(0.99), "monthly_spend"] = np.nan
    users["monthly_spend"] = users["monthly_spend"].fillna(users["monthly_spend"].median())
    users["household_size"] = users["household_size"].fillna(1).clip(1, 20)
    users["gender"] = users["gender"].fillna("missing")

    print(f"  users={len(users)}, watch={len(watch)}, search={len(search)}, rec={len(rec)}, reviews={len(reviews)}")
    return users, movies, watch, reviews, search, rec


def build_tabular(users, watch, search, rec, reviews, movies):
    print("[3/8] Building tabular features...")
    u = users.copy()
    u["subscription_tenure_days"] = ((SNAPSHOT - u["subscription_start_date"]).dt.days).clip(0)
    u["spend_per_household"] = u["monthly_spend"] / u["household_size"]
    u["spend_per_day"] = u["monthly_spend"] / (u["subscription_tenure_days"] + 1)

    # ── Признаки жизненного цикла подписки ─────────────────────────────────
    # Дней от отмены до SNAPSHOT (сколько льготного периода уже прошло)
    # Отрицательное = подписка уже деактивирована до SNAPSHOT (для churned)
    if "subscription_cancel_date" in u.columns:
        u["days_since_cancel"] = (
            (SNAPSHOT - u["subscription_cancel_date"]).dt.days
        ).fillna(-1).clip(-999, 365)
        # 1 = пользователь вручную отменил (неважно когда)
        u["is_manually_cancelled"] = u["subscription_cancel_date"].notna().astype(int)
    else:
        u["days_since_cancel"] = -1
        u["is_manually_cancelled"] = 0

    if "subscription_deactivation_date" in u.columns:
        # Дней до деактивации (>0 = ещё активен, <=0 = уже деактивирован)
        u["days_to_deactivation"] = (
            (u["subscription_deactivation_date"] - SNAPSHOT).dt.days
        ).fillna(9999).clip(-999, 365)
        # Льготный период: отменил руками, но деактивация ещё впереди
        u["is_in_grace_period"] = (
            u["is_manually_cancelled"].eq(1) & u["days_to_deactivation"].gt(0)
        ).astype(int)
        # Срок предупреждения: сколько дней заранее отменил до деактивации
        u["cancel_lead_days"] = (
            (u["subscription_deactivation_date"] - u["subscription_cancel_date"]).dt.days
        ).fillna(0).clip(0, 90)
    else:
        u["days_to_deactivation"] = 9999
        u["is_in_grace_period"] = 0
        u["cancel_lead_days"] = 0
    # ────────────────────────────────────────────────────────────────────────

    w = watch.copy()
    w["watch_duration_minutes"] = w["watch_duration_minutes"].fillna(0).clip(0, 600)
    w["progress_percentage"] = w["progress_percentage"].fillna(0).clip(0, 100)
    w["user_rating"] = w["user_rating"].fillna(0)
    w["is_download"] = w["is_download"].fillna(False).astype(int)
    w["completed"] = (w["action"] == "completed").astype(int)
    w["paused"] = (w["action"] == "paused").astype(int)
    w["stopped"] = (w["action"] == "stopped").astype(int)
    w["early_drop"] = ((w["progress_percentage"] < 20) & (w["action"] == "stopped")).astype(int)
    w["is_weekend"] = w["watch_date"].dt.dayofweek.isin([5, 6]).astype(int)
    w["same_movie"] = w.groupby("user_id")["movie_id"].shift(1) == w["movie_id"]
    w["rewatch"] = w["same_movie"].fillna(False).astype(int)

    wf = w.groupby("user_id").agg(
        total_sessions=("session_id", "count"),
        avg_watch_time=("watch_duration_minutes", "mean"),
        median_watch_time=("watch_duration_minutes", "median"),
        std_watch_time=("watch_duration_minutes", "std"),
        total_watch_time=("watch_duration_minutes", "sum"),
        avg_progress=("progress_percentage", "mean"),
        completion_rate=("completed", "mean"),
        pause_rate=("paused", "mean"),
        stop_rate=("stopped", "mean"),
        download_rate=("is_download", "mean"),
        unique_movies_watched=("movie_id", pd.Series.nunique),
        avg_user_rating=("user_rating", "mean"),
        early_drop_rate=("early_drop", "mean"),
        binge_ratio=("completed", lambda x: (x.rolling(3, min_periods=1).sum() >= 2).mean()),
        weekend_engagement_ratio=("is_weekend", "mean"),
        rewatch_rate=("rewatch", "mean"),
    ).fillna(0).reset_index()

    spu = w.groupby("user_id").size()
    dr = w.groupby("user_id")["watch_date"].agg(lambda x: (x.max() - x.min()).days + 1)
    spd = (spu / dr.clip(lower=1)).reset_index()
    spd.columns = ["user_id", "sessions_per_day"]
    wf = wf.merge(spd, on="user_id", how="left").fillna(0)
    wf["series_abandon_rate"] = wf["stop_rate"] * (1 - wf["completion_rate"])
    wf["genre_hop_rate"] = wf["unique_movies_watched"] / (wf["total_sessions"] + 1)

    s = search.copy()
    s["clicked_result_position"] = s["clicked_result_position"].fillna(0)
    s["search_duration_seconds"] = s["search_duration_seconds"].fillna(0).clip(0, 300)
    s["no_click"] = (s["clicked_result_position"] == 0).astype(int)
    s["used_filters"] = s["used_filters"].fillna(False).astype(int)
    s["has_typo"] = s["had_typo"].fillna(False).astype(int)
    sf = s.groupby("user_id").agg(
        total_searches=("search_id", "count"),
        unique_queries=("search_query", pd.Series.nunique),
        avg_results_returned=("results_returned", "mean"),
        no_click_rate=("no_click", "mean"),
        avg_clicked_position=("clicked_result_position", "mean"),
        avg_search_duration=("search_duration_seconds", "mean"),
        filters_usage_rate=("used_filters", "mean"),
        typo_rate=("has_typo", "mean"),
    ).fillna(0).reset_index()
    sf["search_to_watch_ratio"] = sf["total_searches"] / (wf.set_index("user_id")["total_sessions"].reindex(sf["user_id"]).fillna(1) + 1)
    sf["search_frustration_score"] = sf["no_click_rate"] + sf["typo_rate"] + (1 / (sf["avg_results_returned"] + 1))

    r = rec.copy()
    r["was_clicked"] = r["was_clicked"].fillna(False).astype(int)
    r["recommendation_score"] = r["recommendation_score"].fillna(0)
    r["position_in_list"] = r["position_in_list"].fillna(0)
    rf = r.groupby("user_id").agg(
        total_recs=("recommendation_id", "count"),
        rec_ctr=("was_clicked", "mean"),
        avg_rec_score=("recommendation_score", "mean"),
        avg_rec_position=("position_in_list", "mean"),
    ).fillna(0).reset_index()
    rf["ignored_rec_rate"] = 1 - rf["rec_ctr"]

    rec_sorted = rec.sort_values(["user_id", "recommendation_date"])
    rec_sorted["not_clicked"] = (~rec_sorted["was_clicked"].fillna(False).astype(bool)).astype(int)
    streaks = rec_sorted.groupby("user_id")["not_clicked"].transform(
        lambda x: x.groupby((x != x.shift()).cumsum()).cumcount() + 1
    )
    rec_sorted["click_streak"] = streaks * rec_sorted["not_clicked"]
    rec_streak = rec_sorted.groupby("user_id")["click_streak"].max().reset_index()
    rec_streak.columns = ["user_id", "rec_ignore_streak"]
    rf = rf.merge(rec_streak, on="user_id", how="left").fillna(0)

    rv = reviews.copy()
    rv["rating"] = rv["rating"].fillna(0)
    rv["sentiment_score"] = rv["sentiment_score"].fillna(0)
    rv["helpful_votes"] = rv["helpful_votes"].fillna(0)
    rv["total_votes"] = rv["total_votes"].fillna(0)
    rv["helpful_ratio"] = rv["helpful_votes"] / (rv["total_votes"] + 1)
    rv["is_verified_watch"] = rv["is_verified_watch"].fillna(False).astype(int)
    rv["is_positive"] = (rv["rating"] >= 4).astype(int)
    rv["is_negative"] = (rv["rating"] <= 2).astype(int)
    rvf = rv.groupby("user_id").agg(
        total_reviews=("review_id", "count"),
        avg_rating=("rating", "mean"),
        median_rating=("rating", "median"),
        positive_review_rate=("is_positive", "mean"),
        negative_review_rate=("is_negative", "mean"),
        avg_sentiment_score=("sentiment_score", "mean"),
        avg_helpful_ratio=("helpful_ratio", "mean"),
        verified_review_rate=("is_verified_watch", "mean"),
    ).fillna(0).reset_index()

    wm = w.merge(movies, on="movie_id", how="left")
    gp = wm.groupby(["user_id", "genre_primary"]).size().reset_index(name="cnt")
    fav = (
        gp.sort_values(["user_id", "cnt"], ascending=[True, False])
        .drop_duplicates("user_id")[["user_id", "genre_primary"]]
        .rename(columns={"genre_primary": "favorite_genre"})
    )
    mf = wm.groupby("user_id").agg(
        genre_diversity=("genre_primary", pd.Series.nunique),
        avg_imdb_watched=("imdb_rating", "mean"),
        avg_release_year=("release_year", "mean"),
        netflix_original_rate=("is_netflix_original", "mean"),
    ).fillna(0).reset_index()
    mf = mf.merge(fav, on="user_id", how="left")

    df = u[[
        "user_id", "age", "monthly_spend", "household_size",
        "spend_per_household", "spend_per_day", "subscription_tenure_days",
        "days_since_cancel", "is_manually_cancelled",
        "days_to_deactivation", "is_in_grace_period", "cancel_lead_days",
        "gender", "country", "subscription_plan", "primary_device", "churn",
    ]].copy()

    for fd in [wf, sf, rf, rvf, mf]:
        df = df.merge(fd, on="user_id", how="left")

    df["engagement_score"] = (df["avg_watch_time"] + 1) * (df["avg_progress"] + 1) * (df["completion_rate"] + 1)
    df["satisfaction_score"] = (df["avg_rating"] + 1) * (df["rec_ctr"] + 1)
    df["content_fit_score"] = (1 - df["no_click_rate"]) * (1 - df["genre_hop_rate"]) * (df["filters_usage_rate"] + 0.01)
    rewatch = df["rewatch_rate"] if "rewatch_rate" in df.columns else 0
    df["loyalty_index"] = (
        df["subscription_tenure_days"] / 365
        * (df["completion_rate"] + rewatch)
        * (1 - df["stop_rate"])
    )

    df = df.replace([np.inf, -np.inf], 0).fillna(0)
    print(f"  Tabular shape: {df.shape}")
    return df


def safe_col(s, col, default=0):
    if col in s.columns:
        v = s[col].fillna(default)
        if v.dtype == object:
            try:
                return v.astype(float)
            except Exception:
                return pd.Series(default, index=s.index)
        return v
    return pd.Series(default, index=s.index)


def to_int(s, col, default=0):
    v = safe_col(s, col, default)
    try:
        return v.astype(int)
    except Exception:
        return v


def build_sequences(watch, search, rec, reviews, users):
    print("[4/8] Building sequence features...")

    we = pd.DataFrame({
        "user_id": watch["user_id"], "timestamp": watch["watch_date"],
        "value": safe_col(watch, "watch_duration_minutes"),
        "progress": safe_col(watch, "progress_percentage"),
        "rating": safe_col(watch, "user_rating"),
        "results_returned": 0, "no_click": 0, "clicked_pos": 0,
        "rec_score": 0, "rec_clicked": 0, "rec_position": 0,
        "sentiment": 0, "helpful_votes": 0,
        "is_watch": 1, "is_search": 0, "is_rec": 0, "is_review": 0,
        "is_download": to_int(watch, "is_download"),
    })
    se = pd.DataFrame({
        "user_id": search["user_id"], "timestamp": search["search_date"],
        "value": safe_col(search, "search_duration_seconds").clip(0, 300),
        "progress": 0, "rating": 0,
        "results_returned": safe_col(search, "results_returned"),
        "no_click": (safe_col(search, "clicked_result_position") == 0).astype(int),
        "clicked_pos": safe_col(search, "clicked_result_position"),
        "rec_score": 0, "rec_clicked": 0, "rec_position": 0,
        "sentiment": 0, "helpful_votes": 0,
        "is_watch": 0, "is_search": 1, "is_rec": 0, "is_review": 0, "is_download": 0,
    })
    re_df = pd.DataFrame({
        "user_id": rec["user_id"], "timestamp": rec["recommendation_date"],
        "value": 0, "progress": 0, "rating": 0,
        "results_returned": 0, "no_click": 0, "clicked_pos": 0,
        "rec_score": safe_col(rec, "recommendation_score"),
        "rec_clicked": to_int(rec, "was_clicked"),
        "rec_position": safe_col(rec, "position_in_list"),
        "sentiment": 0, "helpful_votes": 0,
        "is_watch": 0, "is_search": 0, "is_rec": 1, "is_review": 0, "is_download": 0,
    })
    rve = pd.DataFrame({
        "user_id": reviews["user_id"], "timestamp": reviews["review_date"],
        "value": 0, "progress": 0,
        "rating": safe_col(reviews, "rating"),
        "results_returned": 0, "no_click": 0, "clicked_pos": 0,
        "rec_score": 0, "rec_clicked": 0, "rec_position": 0,
        "sentiment": safe_col(reviews, "sentiment_score"),
        "helpful_votes": safe_col(reviews, "helpful_votes"),
        "is_watch": 0, "is_search": 0, "is_rec": 0, "is_review": 1, "is_download": 0,
    })

    events = pd.concat([we, se, re_df, rve], ignore_index=True)
    events = events.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    events["time_diff"] = events.groupby("user_id")["timestamp"].diff().dt.total_seconds().fillna(0)
    events["time_diff_log"] = np.log1p(events["time_diff"])
    events["hour"] = events["timestamp"].dt.hour / 23.0
    events["dayofweek"] = events["timestamp"].dt.dayofweek / 6.0
    events["weekend"] = (events["dayofweek"] * 6 >= 5).astype(float)
    events["rolling_mean_value"] = (
        events.groupby("user_id")["value"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
        .fillna(0)
    )
    events["value_diff"] = events.groupby("user_id")["value"].diff().fillna(0)
    events["event_index"] = events.groupby("user_id").cumcount()

    feat_cols = [
        "value", "progress", "rating", "results_returned", "no_click", "clicked_pos",
        "rec_score", "rec_clicked", "rec_position", "sentiment", "helpful_votes",
        "is_watch", "is_search", "is_rec", "is_review", "is_download",
        "time_diff_log", "hour", "dayofweek", "weekend",
        "rolling_mean_value", "value_diff", "event_index",
    ]
    events[feat_cols] = events[feat_cols].fillna(0)

    churn_map = dict(zip(users["user_id"], users["churn"]))
    X_seq, y_seq, uid_list = [], [], []
    for user_id, group in events.groupby("user_id"):
        if user_id not in churn_map:
            continue
        data = group.sort_values("timestamp")[feat_cols].values.astype(np.float32)
        if len(data) >= SEQ_LEN:
            data = data[-SEQ_LEN:]
        else:
            pad = np.zeros((SEQ_LEN - len(data), data.shape[1]), dtype=np.float32)
            data = np.concatenate([pad, data], axis=0)
        X_seq.append(data)
        y_seq.append(churn_map[user_id])
        uid_list.append(user_id)

    print(f"  Sequences: {np.array(X_seq).shape}, Users: {len(uid_list)}")
    return np.array(X_seq), y_seq, uid_list, feat_cols


def prepare_all():
    users, movies, watch, reviews, search, rec = load_and_prepare()
    users, movies, watch, reviews, search, rec = data_cleaning(users, watch, search, rec, reviews, movies)
    tab_df = build_tabular(users, watch, search, rec, reviews, movies)
    X_seq, y_seq, uid_list, feat_cols = build_sequences(watch, search, rec, reviews, users)

    print("[5/8] Encoding & splitting...")
    tab_user = tab_df.set_index("user_id")

    tab_num = np.zeros((len(uid_list), len(NUM_COLS)), dtype=np.float32)
    for i, uid in enumerate(uid_list):
        if uid in tab_user.index:
            row = tab_user.loc[uid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            tab_num[i] = row[NUM_COLS].values.astype(np.float32)

    cat_source_cols = PROFILE_ONLY_CAT_COLS if FEATURE_MODE in {"profile_only", "profile_subscription"} else CAT_COLS
    active_cats = [c for c in cat_source_cols if c in tab_df.columns]
    encoders = {}
    cardinals = {}
    for col in active_cats:
        le = LabelEncoder()
        tab_df[col + "_idx"] = le.fit_transform(tab_df[col].fillna("missing").astype(str))
        encoders[col] = le
        cardinals[col] = len(le.classes_)

    enc_cols = [c + "_idx" for c in active_cats]
    tab_cat_df = tab_df.set_index("user_id")
    tab_cat = np.zeros((len(uid_list), len(active_cats)), dtype=np.int64)
    for i, uid in enumerate(uid_list):
        if uid in tab_cat_df.index:
            row = tab_cat_df.loc[uid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            tab_cat[i] = row[enc_cols].values.astype(np.int64)

    y = np.array(y_seq)
    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y, shuffle=True,
    )

    splits = {}
    for name, arr in [("num", tab_num), ("cat", tab_cat), ("seq", X_seq)]:
        s = StandardScaler()
        tr = arr[train_idx]
        va = arr[val_idx]
        if name == "num":
            tr = s.fit_transform(tr)
            va = s.transform(va)
        elif name == "seq":
            tr_flat = tr.reshape(-1, tr.shape[-1])
            va_flat = va.reshape(-1, va.shape[-1])
            tr = s.fit_transform(tr_flat).reshape(tr.shape)
            va = s.transform(va_flat).reshape(va.shape)
        splits[f"X_train_{name}"] = tr
        splits[f"X_val_{name}"] = va

    splits["y_train"] = y[train_idx]
    splits["y_val"] = y[val_idx]

    print(f"  Train: {len(splits['y_train'])} (churn={splits['y_train'].mean():.3f})")
    print(f"  Val:   {len(splits['y_val'])} (churn={splits['y_val'].mean():.3f})")

    print("[6/8] Feature selection...")
    from scipy import stats as sp_stats

    X_train_num = splits["X_train_num"]
    y_train = splits["y_train"]
    valid_cols = []
    for i in range(len(NUM_COLS)):
        if FEATURE_MODE in {"profile_only", "profile_subscription"} and NUM_COLS[i] not in PROFILE_ONLY_NUM_COLS:
            continue
        if FEATURE_MODE in {"no_leakage", "no_leakage_aggregates"} and NUM_COLS[i] in LEAKAGE_LIKE_AGGREGATES:
            continue
        col_data = X_train_num[:, i]
        if np.var(col_data) < 1e-6:
            continue
        r, p = sp_stats.pointbiserialr(y_train, col_data)
        if abs(r) < 0.01:
            continue
        valid_cols.append(i)

    NUM_COLS_SELECTED = [NUM_COLS[i] for i in valid_cols]
    splits["X_train_num"] = np.ascontiguousarray(X_train_num[:, valid_cols], dtype=np.float64)
    splits["X_val_num"] = np.ascontiguousarray(splits["X_val_num"][:, valid_cols], dtype=np.float64)
    print(f"    Selected {len(NUM_COLS_SELECTED)}/{len(NUM_COLS)} numerical features")
    if FEATURE_MODE in {"no_leakage", "no_leakage_aggregates"}:
        removed = sorted(set(NUM_COLS) & LEAKAGE_LIKE_AGGREGATES)
        print(f"    Feature mode: {FEATURE_MODE} (removed {len(removed)} leakage-like aggregates)")
    elif FEATURE_MODE in {"profile_only", "profile_subscription"}:
        print(f"    Feature mode: {FEATURE_MODE} (profile/subscription tabular baseline)")

    return splits, cardinals, feat_cols, NUM_COLS_SELECTED, encoders


class ChurnDataset(Dataset):
    def __init__(self, num, cat, seq, labels):
        self.num = torch.tensor(num, dtype=torch.float32)
        self.cat = torch.tensor(cat, dtype=torch.long)
        self.seq = torch.tensor(seq, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.num[idx], self.cat[idx], self.seq[idx], self.labels[idx]


class MLPOnly(nn.Module):
    def __init__(self, num_feat, cat_cards):
        super().__init__()
        self.embs = nn.ModuleDict()
        cat_dim = 0
        for n, c in cat_cards.items():
            d = min(8, max(4, c // 2))
            self.embs[n] = nn.Embedding(c, d)
            cat_dim += d
        inp = num_feat + cat_dim
        self.net = nn.Sequential(
            nn.Linear(inp, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )
        self._names = list(cat_cards.keys())

    def forward(self, num_x, cat_x, seq_x):
        ce = [self.embs[n](cat_x[:, i]) for i, n in enumerate(self._names)]
        x = torch.cat([num_x] + ce, dim=1) if ce else num_x
        return self.net(x).squeeze(-1)


class BiLSTMOnly(nn.Module):
    def __init__(self, seq_feat):
        super().__init__()
        self.proj = nn.Linear(seq_feat, 48)
        self.lstm = nn.LSTM(48, 48, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.attn = nn.Linear(96, 1)
        self.head = nn.Sequential(
            nn.Linear(96, 48), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(48, 24), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(24, 1),
        )

    def forward(self, num_x, cat_x, seq_x):
        x = self.proj(seq_x)
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        pooled = (out * w.unsqueeze(-1)).sum(dim=1)
        return self.head(pooled).squeeze(-1)


class TransformerOnly(nn.Module):
    def __init__(self, seq_feat, d_model=32, nhead=4, num_layers=1):
        super().__init__()
        self.proj = nn.Linear(seq_feat, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.2, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(32, 16), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(16, 1),
        )

    def encode(self, seq_x):
        x = self.proj(seq_x) + self.pos_enc
        x = self.transformer(x)
        w = torch.softmax(self.attn_pool(x).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(dim=1)

    def forward(self, num_x, cat_x, seq_x):
        pooled = self.encode(seq_x)
        return self.head(pooled).squeeze(-1)


class HybridBiLSTMMLP(nn.Module):
    def __init__(self, num_feat, cat_cards, seq_feat):
        super().__init__()
        self.embs = nn.ModuleDict()
        cat_dim = 0
        for n, c in cat_cards.items():
            d = min(8, max(4, c // 2))
            self.embs[n] = nn.Embedding(c, d)
            cat_dim += d
        tab_inp = num_feat + cat_dim
        self.tab = nn.Sequential(
            nn.Linear(tab_inp, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.3),
        )
        self.seq_proj = nn.Linear(seq_feat, 32)
        self.lstm = nn.LSTM(32, 32, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.attn = nn.Linear(64, 1)
        self._names = list(cat_cards.keys())
        self.head = nn.Sequential(
            nn.Linear(32 + 64, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(48, 24), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(24, 1),
        )

    def forward(self, num_x, cat_x, seq_x):
        ce = [self.embs[n](cat_x[:, i]) for i, n in enumerate(self._names)]
        tab_in = torch.cat([num_x] + ce, dim=1) if ce else num_x
        tab_out = self.tab(tab_in)
        sx = self.seq_proj(seq_x)
        lstm_out, _ = self.lstm(sx)
        w = torch.softmax(self.attn(lstm_out).squeeze(-1), dim=1)
        seq_out = (lstm_out * w.unsqueeze(-1)).sum(dim=1)
        return self.head(torch.cat([tab_out, seq_out], dim=1)).squeeze(-1)


class HybridTransformerMLP(nn.Module):
    def __init__(self, num_feat, cat_cards, seq_feat, d_model=32, nhead=4, num_layers=1):
        super().__init__()
        self.embs = nn.ModuleDict()
        cat_dim = 0
        for n, c in cat_cards.items():
            d = min(8, max(4, c // 2))
            self.embs[n] = nn.Embedding(c, d)
            cat_dim += d
        tab_inp = num_feat + cat_dim
        self.tab = nn.Sequential(
            nn.Linear(tab_inp, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.3),
        )
        self.seq_proj = nn.Linear(seq_feat, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.2, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self._names = list(cat_cards.keys())
        self.head = nn.Sequential(
            nn.Linear(32 + d_model, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(48, 24), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(24, 1),
        )

    def forward(self, num_x, cat_x, seq_x):
        ce = [self.embs[n](cat_x[:, i]) for i, n in enumerate(self._names)]
        tab_in = torch.cat([num_x] + ce, dim=1) if ce else num_x
        tab_out = self.tab(tab_in)
        sx = self.seq_proj(seq_x) + self.pos_enc
        tx = self.transformer(sx)
        w = torch.softmax(self.attn_pool(tx).squeeze(-1), dim=1)
        seq_out = (tx * w.unsqueeze(-1)).sum(dim=1)
        return self.head(torch.cat([tab_out, seq_out], dim=1)).squeeze(-1)


def make_loader(X_num, X_cat, X_seq, y, train=True):
    ds = ChurnDataset(X_num, X_cat, X_seq, y)
    if train:
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)


def train_model(model, train_loader, val_loader, device, run_seed):
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)

    y_arr = np.array([train_loader.dataset[i][3].item() for i in range(len(train_loader.dataset))])
    neg = (y_arr == 0).sum()
    pos = (y_arr == 1).sum()
    pw = torch.tensor(neg / (pos + 1e-6), dtype=torch.float32).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-6)

    best_auc, best_state, patience = 0, None, 0

    for epoch in range(EPOCHS):
        model.train()
        for num_x, cat_x, seq_x, labels in train_loader:
            num_x, cat_x, seq_x, labels = (
                num_x.to(device), cat_x.to(device), seq_x.to(device), labels.to(device)
            )
            optimizer.zero_grad()
            loss = criterion(model(num_x, cat_x, seq_x), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, labs = [], []
        with torch.no_grad():
            for num_x, cat_x, seq_x, labels in val_loader:
                num_x, cat_x, seq_x = num_x.to(device), cat_x.to(device), seq_x.to(device)
                preds.extend(torch.sigmoid(model(num_x, cat_x, seq_x)).cpu().numpy())
                labs.extend(labels.numpy())

        auc = roc_auc_score(labs, preds)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= 15:
            break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_auc


def eval_model(model, loader, device):
    model.eval()
    preds, labs = [], []
    with torch.no_grad():
        for num_x, cat_x, seq_x, labels in loader:
            num_x, cat_x, seq_x = num_x.to(device), cat_x.to(device), seq_x.to(device)
            preds.extend(torch.sigmoid(model(num_x, cat_x, seq_x)).cpu().numpy())
            labs.extend(labels.numpy())
    return np.array(preds), np.array(labs)


def extract_transformer_embeddings(model, loader, device):
    model.eval()
    embeddings = []
    with torch.no_grad():
        for _, _, seq_x, _ in loader:
            seq_x = seq_x.to(device)
            embeddings.append(model.encode(seq_x).cpu().numpy())
    return np.ascontiguousarray(np.vstack(embeddings), dtype=np.float64)


def train_baseline_lgb(X_train, y_train, X_val, y_val):
    if not HAS_LGB:
        return None, np.array([]), 0.0
    X_train = np.ascontiguousarray(X_train, dtype=np.float64)
    X_val = np.ascontiguousarray(X_val, dtype=np.float64)
    clf = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=31, max_depth=6,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, random_state=SEED,
        class_weight="balanced", verbose=-1, n_jobs=1,
    )
    clf.fit(X_train, y_train)
    preds = clf.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, preds)
    return clf, preds, auc


def train_baseline_xgb(X_train, y_train, X_val, y_val):
    if not HAS_XGB:
        return None, np.array([]), 0.0
    try:
        clf = xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0, random_state=SEED,
            scale_pos_weight=float((y_train == 0).sum()) / float((y_train == 1).sum()),
            verbosity=0, n_jobs=1, tree_method="hist",
        )
        clf.fit(X_train, y_train)
        preds = clf.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, preds)
        return clf, preds, auc
    except Exception:
        return None, np.array([]), 0.0


def train_baseline_catboost(X_train, y_train, X_val, y_val):
    if not HAS_CB:
        return None, np.array([]), 0.0
    model = CatBoostClassifier(
        iterations=200,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=SEED,
        verbose=0,
        eval_metric="AUC",
        auto_class_weights="Balanced",
        border_count=64,
        task_type="CPU",
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=0)
    preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, preds)
    return model, preds, auc


def train_lgb_with_transformer_embeddings(splits, feat_cols):
    if not HAS_LGB:
        return None, np.array([]), 0.0, 0.0

    print("\n  Training Transformer feature extractor for LightGBM...")
    tr_loader = make_loader(
        splits["X_train_num"], splits["X_train_cat"],
        splits["X_train_seq"], splits["y_train"], train=True,
    )
    va_loader = make_loader(
        splits["X_val_num"], splits["X_val_cat"],
        splits["X_val_seq"], splits["y_val"], train=False,
    )

    transformer = TransformerOnly(len(feat_cols)).to(DEVICE)
    transformer, transformer_auc = train_model(transformer, tr_loader, va_loader, DEVICE, SEED)

    tr_embed_loader = make_loader(
        splits["X_train_num"], splits["X_train_cat"],
        splits["X_train_seq"], splits["y_train"], train=False,
    )
    va_embed_loader = make_loader(
        splits["X_val_num"], splits["X_val_cat"],
        splits["X_val_seq"], splits["y_val"], train=False,
    )

    train_emb = extract_transformer_embeddings(transformer, tr_embed_loader, DEVICE)
    val_emb = extract_transformer_embeddings(transformer, va_embed_loader, DEVICE)

    X_train = np.ascontiguousarray(np.hstack([splits["X_train_num"], train_emb]), dtype=np.float64)
    X_val = np.ascontiguousarray(np.hstack([splits["X_val_num"], val_emb]), dtype=np.float64)

    lgb_model, preds, auc = train_baseline_lgb(
        X_train, splits["y_train"], X_val, splits["y_val"],
    )
    return lgb_model, preds, auc, transformer_auc


def compute_permutation_importance(model, val_loader, device, num_cols):
    print("[Feature importance] Permutation importance (top-20 features by variance)...")
    base_preds, base_labels = eval_model(model, val_loader, device)
    base_auc = roc_auc_score(base_labels, base_preds)

    val_num = torch.cat([num_x for num_x, *_ in val_loader], dim=0).cpu().numpy()
    variances = [(i, float(np.var(val_num[:, i]))) for i in range(len(num_cols))]
    top_indices = [i for i, _ in sorted(variances, key=lambda x: x[1], reverse=True)[:20]]

    importance = {}
    for col_idx in top_indices:
        col_name = num_cols[col_idx]
        X_num_perturbed = []
        for num_x, cat_x, seq_x, labels in val_loader:
            perturbed = num_x.clone()
            perturbed[:, col_idx] = torch.tensor(
                np.random.permutation(perturbed[:, col_idx].numpy()),
                dtype=torch.float32,
            )
            X_num_perturbed.append((perturbed, cat_x, seq_x, labels))

        perm_loader = DataLoader(
            ChurnDataset(
                torch.cat([p[0] for p in X_num_perturbed]),
                torch.cat([p[1] for p in X_num_perturbed]),
                torch.cat([p[2] for p in X_num_perturbed]),
                torch.cat([p[3] for p in X_num_perturbed]),
            ),
            batch_size=BATCH_SIZE,
        )
        pp, pl = eval_model(model, perm_loader, device)
        perm_auc = roc_auc_score(pl, pp)
        importance[col_name] = base_auc - perm_auc

    sorted_imp = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)
    print("\n  TOP-20 Feature Importance (permutation AUC drop):")
    for i, (name, imp) in enumerate(sorted_imp[:20]):
        bar = "#" * int(abs(imp) * 100)
        print(f"    {i+1:2d}. {name:30s}  {imp:+.4f}  {bar}")
    return dict(sorted_imp)


def analyze_sequence_patterns(splits, feat_cols):
    print("\n  === Sequential Pattern Analysis ===")
    X_train_seq = splits["X_train_seq"]
    y_train = splits["y_train"]

    churn_mask = y_train == 1
    active_mask = y_train == 0

    churn_seqs = X_train_seq[churn_mask]
    active_seqs = X_train_seq[active_mask]

    key_indices = []
    key_names = []
    for name in ["value", "progress", "is_watch", "is_search", "rec_clicked", "rolling_mean_value", "value_diff"]:
        if name in feat_cols:
            key_indices.append(feat_cols.index(name))
            key_names.append(name)

    print(f"\n  {'Feature':20s} | {'Active (last 5)':>15s} | {'Churned (last 5)':>15s} | {'Delta':>8s}")
    print("  " + "-" * 72)

    for ki, kn in zip(key_indices, key_names):
        active_mean = active_seqs[:, -5:, ki].mean()
        churn_mean = churn_seqs[:, -5:, ki].mean()
        delta = churn_mean - active_mean
        marker = " <<<" if abs(delta) > 0.02 else ""
        print(f"  {kn:20s} | {active_mean:15.4f} | {churn_mean:15.4f} | {delta:+.4f}{marker}")


FEATURE_GROUPS = {
    "watch_behavior": [
        "total_sessions", "avg_watch_time", "median_watch_time", "std_watch_time",
        "total_watch_time", "avg_progress", "completion_rate", "pause_rate",
        "stop_rate", "download_rate", "unique_movies_watched", "avg_user_rating",
        "sessions_per_day", "early_drop_rate", "series_abandon_rate",
        "binge_ratio", "weekend_engagement_ratio", "rewatch_rate",
    ],
    "search_behavior": [
        "total_searches", "unique_queries", "avg_results_returned",
        "no_click_rate", "avg_clicked_position", "avg_search_duration",
        "filters_usage_rate", "typo_rate", "search_to_watch_ratio",
        "search_frustration_score",
    ],
    "rec_behavior": [
        "total_recs", "rec_ctr", "avg_rec_score", "avg_rec_position",
        "ignored_rec_rate", "rec_ignore_streak",
    ],
    "review_sentiment": [
        "total_reviews", "avg_rating", "median_rating",
        "positive_review_rate", "negative_review_rate",
        "avg_sentiment_score", "avg_helpful_ratio", "verified_review_rate",
    ],
    "user_profile": [
        "age", "monthly_spend", "household_size",
        "spend_per_household", "spend_per_day", "subscription_tenure_days",
    ],
    "content_prefs": [
        "genre_diversity", "genre_hop_rate", "avg_imdb_watched",
        "avg_release_year", "netflix_original_rate",
    ],
    "composite_scores": [
        "engagement_score", "satisfaction_score", "content_fit_score", "loyalty_index",
    ],
}


def run_ablation(X_train_num, y_train, X_val_num, y_val, num_cols):
    if not HAS_LGB:
        print("\n  ABLATION STUDY — SKIPPED (LightGBM unavailable)")
        return {}

    print(f"\n{'=' * 70}")
    print("  ABLATION STUDY")
    print(f"{'=' * 70}")

    baseline_lgb, _, baseline_auc = train_baseline_lgb(X_train_num, y_train, X_val_num, y_val)
    if baseline_auc == 0.0:
        return {}

    print(f"  Baseline LightGBM AUC: {baseline_auc:.4f}")

    ablation_results = {}
    groups = ["user_profile", "watch_behavior", "search_behavior",
              "rec_behavior", "review_sentiment", "content_prefs", "composite_scores"]

    for group_name in groups:
        remove_cols = set(FEATURE_GROUPS[group_name])
        keep_indices = [i for i, c in enumerate(num_cols) if c not in remove_cols]
        if len(keep_indices) < 5:
            continue

        X_tr_abl = X_train_num[:, keep_indices]
        X_val_abl = X_val_num[:, keep_indices]

        _, _, abl_auc = train_baseline_lgb(X_tr_abl, y_train, X_val_abl, y_val)
        delta = abl_auc - baseline_auc
        ablation_results[group_name] = {"auc": abl_auc, "delta": delta, "n_removed": len(remove_cols)}
        bar = "#" * int(abs(delta) * 200)
        direction = "v" if delta < 0 else "^"
        print(f"  -{group_name:25s} ({len(remove_cols):2d} feat): AUC={abl_auc:.4f}  delta={delta:+.4f} {direction} {bar}")

    return ablation_results


def run_kfold_cv(splits, cardinals, feat_cols, num_cols, n_folds=5):
    print(f"\n{'=' * 70}")
    print(f"  {n_folds}-FOLD CROSS-VALIDATION")
    print(f"{'=' * 70}")

    X_num = np.concatenate([splits["X_train_num"], splits["X_val_num"]])
    X_cat = np.concatenate([splits["X_train_cat"], splits["X_val_cat"]])
    X_seq = np.concatenate([splits["X_train_seq"], splits["X_val_seq"]])
    y = np.concatenate([splits["y_train"], splits["y_val"]])

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    architectures = {
        "MLP-Only": lambda: MLPOnly(len(num_cols), cardinals),
        "BiLSTM-Only": lambda: BiLSTMOnly(len(feat_cols)),
        "Hybrid-BiLSTM": lambda: HybridBiLSTMMLP(len(num_cols), cardinals, len(feat_cols)),
        "Transformer-Only": lambda: TransformerOnly(len(feat_cols)),
        "Hybrid-Transformer": lambda: HybridTransformerMLP(len(num_cols), cardinals, len(feat_cols)),
    }

    cv_results = {name: [] for name in architectures}

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(X_num, y)):
        print(f"\n  Fold {fold_i+1}/{n_folds}")
        for arch_name, arch_fn in architectures.items():
            X_tr_num = X_num[train_idx]
            X_val_num_fold = X_num[val_idx]
            sc = StandardScaler()
            X_tr_num = sc.fit_transform(X_tr_num)
            X_val_num_fold = sc.transform(X_val_num_fold)

            tr_loader = make_loader(X_tr_num, X_cat[train_idx], X_seq[train_idx], y[train_idx], train=True)
            va_loader = make_loader(X_val_num_fold, X_cat[val_idx], X_seq[val_idx], y[val_idx], train=False)

            model = arch_fn().to(DEVICE)
            model, auc = train_model(model, tr_loader, va_loader, DEVICE, SEED + fold_i)
            cv_results[arch_name].append(auc)

    print(f"\n  {'Architecture':25s} | {'Mean AUC':>8s} | {'Std AUC':>8s} | {'Min':>8s} | {'Max':>8s}")
    print("  " + "-" * 65)
    for name, aucs in cv_results.items():
        print(f"  {name:25s} | {np.mean(aucs):8.4f} | {np.std(aucs):8.4f} | {min(aucs):8.4f} | {max(aucs):8.4f}")

    return cv_results


def analyze_errors(preds, labels, threshold, splits, num_cols):
    print(f"\n{'=' * 70}")
    print("  ERROR ANALYSIS")
    print(f"{'=' * 70}")

    pred_bin = (preds > threshold).astype(int)
    fp_mask = (pred_bin == 1) & (labels == 0)
    fn_mask = (pred_bin == 0) & (labels == 1)
    tp_mask = (pred_bin == 1) & (labels == 1)
    tn_mask = (pred_bin == 0) & (labels == 0)

    print(f"\n  Confusion at threshold={threshold:.2f}:")
    print(f"    TP={tp_mask.sum()}  FP={fp_mask.sum()}  FN={fn_mask.sum()}  TN={tn_mask.sum()}")

    X_val = splits["X_val_num"]

    print(f"\n  {'Metric':30s} | {'TP':>8s} | {'FP':>8s} | {'FN':>8s} | {'TN':>8s}")
    print("  " + "-" * 75)

    key_features = ["early_drop_rate", "completion_rate", "no_click_rate",
                    "rec_ctr", "subscription_tenure_days", "loyalty_index",
                    "binge_ratio", "search_frustration_score"]
    for feat_name in key_features:
        if feat_name not in num_cols:
            continue
        idx = num_cols.index(feat_name)
        tp_mean = X_val[tp_mask, idx].mean() if tp_mask.sum() > 0 else 0
        fp_mean = X_val[fp_mask, idx].mean() if fp_mask.sum() > 0 else 0
        fn_mean = X_val[fn_mask, idx].mean() if fn_mask.sum() > 0 else 0
        tn_mean = X_val[tn_mask, idx].mean() if tn_mask.sum() > 0 else 0
        print(f"  {feat_name:30s} | {tp_mean:8.3f} | {fp_mean:8.3f} | {fn_mean:8.3f} | {tn_mean:8.3f}")


def main():
    t0 = time.time()
    print("=" * 70)
    print("  CHURN PREDICTION — Full Pipeline (CatBoost + Neural Nets)")
    print(f"  FEATURE_MODE={FEATURE_MODE}")
    print("=" * 70)

    splits, cardinals, feat_cols, num_cols, encoders = prepare_all()

    train_loader = make_loader(
        splits["X_train_num"], splits["X_train_cat"],
        splits["X_train_seq"], splits["y_train"], train=True,
    )
    val_loader = make_loader(
        splits["X_val_num"], splits["X_val_cat"],
        splits["X_val_seq"], splits["y_val"], train=False,
    )

    baseline_results = {}

    if HAS_LGB or HAS_XGB or HAS_CB:
        print(f"\n{'=' * 70}")
        print("  BASELINES — Gradient Boosting (tabular only)")
        print(f"{'=' * 70}")

    if HAS_LGB:
        lgb_model, lgb_preds, lgb_auc = train_baseline_lgb(
            splits["X_train_num"], splits["y_train"],
            splits["X_val_num"], splits["y_val"],
        )
        if lgb_auc > 0:
            lgb_ap = average_precision_score(splits["y_val"], lgb_preds)
            print(f"  LightGBM:       AUC={lgb_auc:.4f}  AP={lgb_ap:.4f}")
            baseline_results["LightGBM"] = {
                "mean_auc": lgb_auc, "best_auc": lgb_auc, "ap": lgb_ap,
                "accuracy": accuracy_score(splits["y_val"], (lgb_preds > 0.5).astype(int)),
                "best_f1": 0, "best_threshold": 0.5, "run_aucs": [lgb_auc],
                "model": None, "preds": lgb_preds, "labels": splits["y_val"],
            }

    if HAS_XGB:
        try:
            xgb_model, xgb_preds, xgb_auc = train_baseline_xgb(
                splits["X_train_num"], splits["y_train"],
                splits["X_val_num"], splits["y_val"],
            )
            if xgb_auc > 0:
                xgb_ap = average_precision_score(splits["y_val"], xgb_preds)
                print(f"  XGBoost:        AUC={xgb_auc:.4f}  AP={xgb_ap:.4f}")
                baseline_results["XGBoost"] = {
                    "mean_auc": xgb_auc, "best_auc": xgb_auc, "ap": xgb_ap,
                    "accuracy": accuracy_score(splits["y_val"], (xgb_preds > 0.5).astype(int)),
                    "best_f1": 0, "best_threshold": 0.5, "run_aucs": [xgb_auc],
                    "model": None, "preds": xgb_preds, "labels": splits["y_val"],
                }
        except Exception as e:
            print(f"  XGBoost: skipped ({e})")

    if HAS_CB:
        cb_model, cb_preds, cb_auc = train_baseline_catboost(
            splits["X_train_num"], splits["y_train"],
            splits["X_val_num"], splits["y_val"],
        )
        if cb_auc > 0:
            cb_ap = average_precision_score(splits["y_val"], cb_preds)
            print(f"  CatBoost:       AUC={cb_auc:.4f}  AP={cb_ap:.4f}")
            baseline_results["CatBoost"] = {
                "mean_auc": cb_auc, "best_auc": cb_auc, "ap": cb_ap,
                "accuracy": accuracy_score(splits["y_val"], (cb_preds > 0.5).astype(int)),
                "best_f1": 0, "best_threshold": 0.5, "run_aucs": [cb_auc],
                "model": None, "preds": cb_preds, "labels": splits["y_val"],
            }

    if HAS_LGB:
        _, lgb_tr_preds, lgb_tr_auc, tr_auc = train_lgb_with_transformer_embeddings(
            splits, feat_cols,
        )
        if lgb_tr_auc > 0:
            lgb_tr_ap = average_precision_score(splits["y_val"], lgb_tr_preds)
            print(
                f"  LightGBM+TransformerEmb: AUC={lgb_tr_auc:.4f}  "
                f"AP={lgb_tr_ap:.4f}  extractor_AUC={tr_auc:.4f}"
            )
            baseline_results["LightGBM+TransformerEmb"] = {
                "mean_auc": lgb_tr_auc, "best_auc": lgb_tr_auc, "ap": lgb_tr_ap,
                "accuracy": 0, "best_f1": 0, "best_threshold": 0.5, "run_aucs": [lgb_tr_auc],
                "extractor_auc": tr_auc,
                "model": None, "preds": lgb_tr_preds, "labels": splits["y_val"],
            }

    for bname, br in baseline_results.items():
        f1s = []
        for t in np.arange(0.2, 0.8, 0.01):
            cm = confusion_matrix(br["labels"], (br["preds"] > t).astype(int))
            f1s.append(2 * cm[1, 1] / (2 * cm[1, 1] + cm[0, 1] + cm[1, 0] + 1e-8))
        br["best_f1"] = max(f1s)
        br["best_threshold"] = np.arange(0.2, 0.8, 0.01)[np.argmax(f1s)]
        br["accuracy"] = accuracy_score(br["labels"], (br["preds"] > br["best_threshold"]).astype(int))

    architectures = {
        "MLP-Only (Tabular)": lambda: MLPOnly(len(num_cols), cardinals),
        "BiLSTM-Only (Sequence)": lambda: BiLSTMOnly(len(feat_cols)),
        "Hybrid (BiLSTM+MLP)": lambda: HybridBiLSTMMLP(len(num_cols), cardinals, len(feat_cols)),
        "Transformer-Only": lambda: TransformerOnly(len(feat_cols)),
        "Hybrid (Transformer+MLP)": lambda: HybridTransformerMLP(len(num_cols), cardinals, len(feat_cols), d_model=48),
    }

    results = {}

    for arch_name, arch_fn in architectures.items():
        print(f"\n{'=' * 70}")
        print(f"  Architecture: {arch_name}")
        print(f"{'=' * 70}")

        run_aucs = []
        for run in range(NUM_RUNS):
            rs = SEED + run * 137
            model = arch_fn().to(DEVICE)
            n_p = sum(p.numel() for p in model.parameters())
            print(f"  Run {run+1}/{NUM_RUNS}  params={n_p:,}  seed={rs}", end="  ")

            model, auc = train_model(model, train_loader, val_loader, DEVICE, rs)
            run_aucs.append(auc)
            print(f"val_auc={auc:.4f}")

        mean_auc = np.mean(run_aucs)
        std_auc = np.std(run_aucs)

        best_run = np.argmax(run_aucs)
        best_model = arch_fn().to(DEVICE)
        best_model, best_auc = train_model(
            best_model, train_loader, val_loader, DEVICE, SEED + best_run * 137
        )

        preds, labels = eval_model(best_model, val_loader, DEVICE)
        ap = average_precision_score(labels, preds)
        acc = accuracy_score(labels, (preds > 0.5).astype(int))

        f1s = []
        for t in np.arange(0.2, 0.8, 0.01):
            cm = confusion_matrix(labels, (preds > t).astype(int))
            f1s.append(2 * cm[1, 1] / (2 * cm[1, 1] + cm[0, 1] + cm[1, 0] + 1e-8))
        best_t = np.arange(0.2, 0.8, 0.01)[np.argmax(f1s)]
        best_f1 = max(f1s)

        results[arch_name] = {
            "mean_auc": mean_auc, "std_auc": std_auc,
            "best_auc": best_auc, "ap": ap, "accuracy": acc,
            "best_f1": best_f1, "best_threshold": best_t,
            "run_aucs": run_aucs, "model": best_model, "preds": preds, "labels": labels,
        }

        print(f"\n  >>> {arch_name}: AUC={mean_auc:.4f}+/-{std_auc:.4f}  AP={ap:.4f}  ACC={acc:.4f}  F1={best_f1:.4f}")

    all_results = {**baseline_results, **results}
    print(f"\n{'=' * 70}")
    print("  COMPARISON SUMMARY (Baselines + Neural Networks)")
    print(f"{'=' * 70}")
    print(f"  {'Architecture':35s} | {'AUC':>8s} | {'AP':>6s} | {'F1':>6s} | {'Acc':>6s} | {'Type':>10s}")
    print("  " + "-" * 85)
    for name, r in all_results.items():
        model_type = "baseline" if name in baseline_results else "neural"
        auc_val = r["mean_auc"] if "mean_auc" in r else r["best_auc"]
        print(f"  {name:35s} | {auc_val:8.4f} | {r['ap']:6.4f} | {r['best_f1']:6.4f} | {r['accuracy']:6.4f} | {model_type:>10s}")

    best_arch = max(all_results, key=lambda x: all_results[x]["best_auc"])
    print(f"\n  Best overall: {best_arch} (AUC={all_results[best_arch]['best_auc']:.4f})")

    best_nn = max(results, key=lambda x: results[x]["best_auc"])
    print(f"  Best neural:  {best_nn} (AUC={results[best_nn]['best_auc']:.4f})")

    best_bl = ""
    if baseline_results:
        best_bl = max(baseline_results, key=lambda x: baseline_results[x]["best_auc"])
        print(f"  Best baseline: {best_bl} (AUC={baseline_results[best_bl]['best_auc']:.4f})")

    print(f"\n  Classification report ({best_arch}, thresh={all_results[best_arch]['best_threshold']:.2f}):")
    preds_bin = (all_results[best_arch]["preds"] > all_results[best_arch]["best_threshold"]).astype(int)
    print(classification_report(all_results[best_arch]["labels"], preds_bin, digits=4))
    print(f"  Confusion Matrix:\n{confusion_matrix(all_results[best_arch]['labels'], preds_bin)}")

    if all_results[best_arch]["model"] is not None:
        importance = compute_permutation_importance(
            all_results[best_arch]["model"], val_loader, DEVICE, num_cols
        )
    else:
        importance = {}

    ablation_results = {}

    cv_results = {}

    best_preds = all_results[best_arch]["preds"]
    best_labels = all_results[best_arch]["labels"]
    best_thresh = all_results[best_arch]["best_threshold"]
    analyze_errors(best_preds, best_labels, best_thresh, splits, num_cols)

    analyze_sequence_patterns(splits, feat_cols)

    print(f"\n{'=' * 70}")
    print("  PRODUCT INSIGHTS")
    print(f"{'=' * 70}")

    churn_mask = splits["y_train"] == 1
    active_mask = splits["y_train"] == 0
    X_tr = splits["X_train_num"]

    insight_features = [
        "no_click_rate", "search_to_watch_ratio", "search_frustration_score",
        "early_drop_rate", "completion_rate", "avg_progress", "series_abandon_rate",
        "rec_ctr", "ignored_rec_rate", "rec_ignore_streak",
        "genre_hop_rate", "genre_diversity", "content_fit_score",
        "loyalty_index", "rewatch_rate", "binge_ratio", "weekend_engagement_ratio",
    ]
    for feat in insight_features:
        if feat in num_cols:
            idx = num_cols.index(feat)
            a_mean = X_tr[active_mask, idx].mean()
            c_mean = X_tr[churn_mask, idx].mean()
            print(f"    {feat:30s}: active={a_mean:.3f}  churned={c_mean:.3f}  delta={c_mean - a_mean:+.3f}")

    report = {
        "feature_mode": FEATURE_MODE,
        "removed_leakage_like_aggregates": (
            sorted(set(NUM_COLS) & LEAKAGE_LIKE_AGGREGATES)
            if FEATURE_MODE in {"no_leakage", "no_leakage_aggregates"}
            else []
        ),
        "comparison": {k: {kk: vv for kk, vv in v.items() if kk not in ["model", "preds", "labels", "run_aucs"]} for k, v in all_results.items()},
        "best_architecture": best_arch,
        "best_neural": best_nn,
        "best_baseline": best_bl,
        "top_features": dict(list(sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True))[:20]),
        "ablation": ablation_results,
        "kfold_cv": cv_results,
    }
    with open(DATA_DIR / "model_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        ax = axes[0, 0]
        names_short = list(all_results.keys())
        means = [all_results[n]["mean_auc"] if "mean_auc" in all_results[n] else all_results[n]["best_auc"] for n in names_short]
        types = ["baseline" if n in baseline_results else "neural" for n in names_short]
        colors = ["#4C72B0" if t == "baseline" else "#DD8452" for t in types]
        bars = ax.barh(names_short, means, color=colors, capsize=5)
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("ROC-AUC")
        ax.set_title("Model Comparison")
        for bar, m in zip(bars, means):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"{m:.4f}", va="center")

        ax = axes[0, 1]
        sorted_imp = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)[:15]
        imp_names = [x[0] for x in sorted_imp]
        imp_vals = [x[1] for x in sorted_imp]
        colors_imp = ["#C44E52" if v > 0 else "#4C72B0" for v in imp_vals]
        ax.barh(imp_names, imp_vals, color=colors_imp)
        ax.set_xlabel("AUC drop when permuted")
        ax.set_title("Feature Importance")

        ax = axes[0, 2]
        if ablation_results:
            ablation_names = list(ablation_results.keys())
            ablation_aucs = [ablation_results[n]["auc"] for n in ablation_names]
            ablation_deltas = [ablation_results[n]["delta"] for n in ablation_names]
            colors_abl = ["#C44E52" if d < 0 else "#55A868" for d in ablation_deltas]
            ax.barh(ablation_names, ablation_aucs, color=colors_abl)
            ax.set_xlabel("AUC after removing feature group")
            ax.set_title("Ablation Study")
        else:
            ax.text(0.5, 0.5, "Ablation skipped", ha='center', va='center')
            ax.set_title("Ablation Study")

        ax = axes[1, 0]
        if cv_results:
            cv_names = list(cv_results.keys())
            bp = ax.boxplot([cv_results[n] for n in cv_names], labels=cv_names, patch_artist=True)
            for patch, color in zip(bp['boxes'], ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
            ax.set_ylabel("ROC-AUC")
            ax.set_title("5-Fold CV Stability")
            ax.set_xticklabels(cv_names, rotation=45, ha='right')
        else:
            ax.text(0.5, 0.5, "CV skipped", ha='center', va='center')
            ax.set_title("5-Fold CV Stability")

        ax = axes[1, 1]
        fpr, tpr, _ = roc_curve(best_labels, best_preds)
        ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"AUC={all_results[best_arch]['best_auc']:.4f}")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve ({best_arch})")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1, 2]
        precision, recall, _ = precision_recall_curve(best_labels, best_preds)
        ax.plot(recall, precision, color="#DD8452", lw=2, label=f"AP={all_results[best_arch]['ap']:.4f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"PR Curve ({best_arch})")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(DATA_DIR / "churn_analysis.png", dpi=150)
        print(f"\n  Plots saved to generated/churn_analysis.png")
    except ImportError:
        pass

    elapsed = time.time() - t0
    print(f"\n  Total time: {elapsed:.1f}s")
    print("=" * 70)
    print("  DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
