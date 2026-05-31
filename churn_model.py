import numpy as np
import pandas as pd
import random
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, precision_recall_curve,
)

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path(__file__).parent
SNAPSHOT_DATE = pd.Timestamp("2025-12-31")
CHURN_THRESHOLD_DAYS = 90
SEQ_LEN = 20
BATCH_SIZE = 128
EPOCHS = 200
LEARNING_RATE = 1e-3
NUM_RUNS = 5

print(f"Device: {DEVICE}")


def load_data():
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

    cutoff = SNAPSHOT_DATE
    watch = watch[watch["watch_date"] <= cutoff]
    search = search[search["search_date"] <= cutoff]
    rec = rec[rec["recommendation_date"] <= cutoff]
    reviews = reviews[reviews["review_date"] <= cutoff]

    for t in [watch, search, rec, reviews]:
        t.drop_duplicates(inplace=True)

    return users, movies, watch, reviews, search, rec


def build_target(users, watch, search):
    threshold = SNAPSHOT_DATE - pd.Timedelta(days=CHURN_THRESHOLD_DAYS)
    last_watch = watch.groupby("user_id")["watch_date"].max()
    last_search = search.groupby("user_id")["search_date"].max()
    last_activity = pd.concat([last_watch, last_search], axis=1).max(axis=1)
    inactive_90 = (last_activity < threshold).astype(int)
    users["inactive_90"] = users["user_id"].map(inactive_90).fillna(1).astype(int)
    users["is_active"] = users["is_active"].fillna(0).astype(int)
    users["churn"] = np.where(users["is_active"] == 0, 1, 0)
    return users


def build_tabular_features(users, watch, search, rec, reviews, movies):
    users["age"] = users["age"].fillna(users["age"].median()).clip(10, 100)
    users["monthly_spend"] = users["monthly_spend"].fillna(users["monthly_spend"].median())
    users["household_size"] = users["household_size"].fillna(1).clip(1, 20)
    users["subscription_tenure_days"] = (
        (SNAPSHOT_DATE - users["subscription_start_date"]).dt.days
    ).clip(0)
    users["spend_per_household"] = users["monthly_spend"] / users["household_size"]
    users["spend_per_day"] = users["monthly_spend"] / (users["subscription_tenure_days"] + 1)

    watch["watch_duration_minutes"] = watch["watch_duration_minutes"].fillna(0).clip(0, 600)
    watch["progress_percentage"] = watch["progress_percentage"].fillna(0).clip(0, 100)
    watch["user_rating"] = watch["user_rating"].fillna(0)
    watch["is_download"] = watch["is_download"].fillna(False).astype(int)
    watch["completed"] = (watch["action"] == "completed").astype(int)
    watch["paused"] = (watch["action"] == "paused").astype(int)
    watch["stopped"] = (watch["action"] == "stopped").astype(int)

    watch_feat = watch.groupby("user_id").agg(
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
    ).fillna(0).reset_index()

    spu = watch.groupby("user_id").size()
    dr = watch.groupby("user_id")["watch_date"].agg(lambda x: (x.max() - x.min()).days + 1)
    spd = (spu / dr.clip(lower=1)).reset_index()
    spd.columns = ["user_id", "sessions_per_day"]
    watch_feat = watch_feat.merge(spd, on="user_id", how="left").fillna(0)

    search["clicked_result_position"] = search["clicked_result_position"].fillna(0)
    search["search_duration_seconds"] = search["search_duration_seconds"].fillna(0).clip(0, 300)
    search["no_click"] = (search["clicked_result_position"] == 0).astype(int)
    search["used_filters"] = search["used_filters"].fillna(False).astype(int)
    search["has_typo"] = search["had_typo"].fillna(False).astype(int)

    search_feat = search.groupby("user_id").agg(
        total_searches=("search_id", "count"),
        unique_queries=("search_query", pd.Series.nunique),
        avg_results_returned=("results_returned", "mean"),
        no_click_rate=("no_click", "mean"),
        avg_clicked_position=("clicked_result_position", "mean"),
        avg_search_duration=("search_duration_seconds", "mean"),
        filters_usage_rate=("used_filters", "mean"),
        typo_rate=("has_typo", "mean"),
    ).fillna(0).reset_index()

    rec["was_clicked"] = rec["was_clicked"].fillna(False).astype(int)
    rec["recommendation_score"] = rec["recommendation_score"].fillna(0)
    rec["position_in_list"] = rec["position_in_list"].fillna(0)

    rec_feat = rec.groupby("user_id").agg(
        total_recs=("recommendation_id", "count"),
        rec_ctr=("was_clicked", "mean"),
        avg_rec_score=("recommendation_score", "mean"),
        avg_rec_position=("position_in_list", "mean"),
    ).fillna(0).reset_index()
    rec_feat["ignored_rec_rate"] = 1 - rec_feat["rec_ctr"]

    reviews["rating"] = reviews["rating"].fillna(0)
    reviews["sentiment_score"] = reviews["sentiment_score"].fillna(0)
    reviews["helpful_votes"] = reviews["helpful_votes"].fillna(0)
    reviews["total_votes"] = reviews["total_votes"].fillna(0)
    reviews["helpful_ratio"] = reviews["helpful_votes"] / (reviews["total_votes"] + 1)
    reviews["is_verified_watch"] = reviews["is_verified_watch"].fillna(False).astype(int)
    reviews["is_positive"] = (reviews["rating"] >= 4).astype(int)
    reviews["is_negative"] = (reviews["rating"] <= 2).astype(int)

    reviews_feat = reviews.groupby("user_id").agg(
        total_reviews=("review_id", "count"),
        avg_rating=("rating", "mean"),
        median_rating=("rating", "median"),
        positive_review_rate=("is_positive", "mean"),
        negative_review_rate=("is_negative", "mean"),
        avg_sentiment_score=("sentiment_score", "mean"),
        avg_helpful_ratio=("helpful_ratio", "mean"),
        verified_review_rate=("is_verified_watch", "mean"),
    ).fillna(0).reset_index()

    watch_movies = watch.merge(movies, on="movie_id", how="left")
    genre_pref = (
        watch_movies.groupby(["user_id", "genre_primary"])
        .size().reset_index(name="cnt")
    )
    fav_genre = (
        genre_pref.sort_values(["user_id", "cnt"], ascending=[True, False])
        .drop_duplicates("user_id")[["user_id", "genre_primary"]]
        .rename(columns={"genre_primary": "favorite_genre"})
    )

    movie_feat = watch_movies.groupby("user_id").agg(
        genre_diversity=("genre_primary", pd.Series.nunique),
        avg_imdb_watched=("imdb_rating", "mean"),
        avg_release_year=("release_year", "mean"),
        netflix_original_rate=("is_netflix_original", "mean"),
    ).fillna(0).reset_index()
    movie_feat = movie_feat.merge(fav_genre, on="user_id", how="left")

    df = users[[
        "user_id", "age", "monthly_spend", "household_size",
        "spend_per_household", "spend_per_day", "subscription_tenure_days",
        "gender", "country", "state_province",
        "subscription_plan", "primary_device", "churn",
    ]].copy()

    for feat_df in [watch_feat, search_feat, rec_feat, reviews_feat, movie_feat]:
        df = df.merge(feat_df, on="user_id", how="left")

    df["engagement_score"] = (
        (df["avg_watch_time"] + 1) * (df["avg_progress"] + 1) * (df["completion_rate"] + 1)
    )
    df["satisfaction_score"] = (df["avg_rating"] + 1) * (df["rec_ctr"] + 1)
    df["search_frustration_score"] = (
        df["no_click_rate"] + df["typo_rate"] + (1 / (df["avg_results_returned"] + 1))
    )

    df = df.replace([np.inf, -np.inf], 0).fillna(0)
    return df


def build_sequence_features(watch, search, rec, reviews):
    def make_df(src, timestamp_col, **kwargs):
        d = {"user_id": src["user_id"], "timestamp": src[timestamp_col]}
        for k, v in kwargs.items():
            if isinstance(v, str):
                d[k] = src[v].fillna(0) if src[v].dtype in [np.float64, np.float32, np.int64, float, int] else 0
            elif callable(v):
                d[k] = v(src)
            else:
                d[k] = v
        return pd.DataFrame(d)

    watch_events = make_df(watch, "watch_date",
        value=watch["watch_duration_minutes"].fillna(0),
        progress=watch["progress_percentage"].fillna(0),
        rating=watch["user_rating"].fillna(0),
        results_returned=0, no_click=0, clicked_pos=0,
        rec_score=0, rec_clicked=0, rec_position=0,
        sentiment=0, helpful_votes=0,
        is_watch=1, is_search=0, is_rec=0, is_review=0,
        is_download=watch["is_download"].fillna(False).astype(int),
    )

    search_events = make_df(search, "search_date",
        value=search["search_duration_seconds"].fillna(0).clip(0, 300),
        progress=0, rating=0,
        results_returned=search["results_returned"].fillna(0),
        no_click=(search["clicked_result_position"].fillna(0) == 0).astype(int),
        clicked_pos=search["clicked_result_position"].fillna(0),
        rec_score=0, rec_clicked=0, rec_position=0,
        sentiment=0, helpful_votes=0,
        is_watch=0, is_search=1, is_rec=0, is_review=0, is_download=0,
    )

    rec_events = make_df(rec, "recommendation_date",
        value=0, progress=0, rating=0,
        results_returned=0, no_click=0, clicked_pos=0,
        rec_score=rec["recommendation_score"].fillna(0),
        rec_clicked=rec["was_clicked"].fillna(False).astype(int),
        rec_position=rec["position_in_list"].fillna(0),
        sentiment=0, helpful_votes=0,
        is_watch=0, is_search=0, is_rec=1, is_review=0, is_download=0,
    )

    review_events = make_df(reviews, "review_date",
        value=0, progress=0,
        rating=reviews["rating"].fillna(0),
        results_returned=0, no_click=0, clicked_pos=0,
        rec_score=0, rec_clicked=0, rec_position=0,
        sentiment=reviews["sentiment_score"].fillna(0),
        helpful_votes=reviews["helpful_votes"].fillna(0),
        is_watch=0, is_search=0, is_rec=0, is_review=1, is_download=0,
    )

    events = pd.concat(
        [watch_events, search_events, rec_events, review_events], ignore_index=True
    )
    events = events.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    events["time_diff"] = (
        events.groupby("user_id")["timestamp"].diff().dt.total_seconds().fillna(0)
    )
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

    feature_cols = [
        "value", "progress", "rating",
        "results_returned", "no_click", "clicked_pos",
        "rec_score", "rec_clicked", "rec_position",
        "sentiment", "helpful_votes",
        "is_watch", "is_search", "is_rec", "is_review",
        "is_download",
        "time_diff_log", "hour", "dayofweek", "weekend",
        "rolling_mean_value", "value_diff", "event_index",
    ]

    events[feature_cols] = events[feature_cols].fillna(0)
    return events, feature_cols


def build_sequences_one_per_user(events, feature_cols, users):
    X_seq, y_seq, uid_list = [], [], []
    churn_map = dict(zip(users["user_id"], users["churn"]))

    for user_id, group in events.groupby("user_id"):
        if user_id not in churn_map:
            continue
        group = group.sort_values("timestamp")
        data = group[feature_cols].values.astype(np.float32)

        if len(data) < SEQ_LEN:
            pad_len = SEQ_LEN - len(data)
            padding = np.zeros((pad_len, data.shape[1]), dtype=np.float32)
            data = np.concatenate([padding, data], axis=0)

        else:
            data = data[-SEQ_LEN:]

        X_seq.append(data)
        y_seq.append(churn_map[user_id])
        uid_list.append(user_id)

    return (
        np.array(X_seq, dtype=np.float32),
        np.array(y_seq, dtype=np.int32),
        uid_list,
    )


CAT_COLS = [
    "gender", "country", "state_province",
    "subscription_plan", "primary_device", "favorite_genre",
]

NUM_COLS = [
    "age", "monthly_spend", "household_size",
    "spend_per_household", "spend_per_day", "subscription_tenure_days",
    "total_sessions", "avg_watch_time", "median_watch_time",
    "std_watch_time", "total_watch_time", "avg_progress",
    "completion_rate", "pause_rate", "stop_rate",
    "download_rate", "unique_movies_watched", "avg_user_rating", "sessions_per_day",
    "total_searches", "unique_queries", "avg_results_returned",
    "no_click_rate", "avg_clicked_position", "avg_search_duration",
    "filters_usage_rate", "typo_rate",
    "total_recs", "rec_ctr", "avg_rec_score", "avg_rec_position", "ignored_rec_rate",
    "total_reviews", "avg_rating", "median_rating",
    "positive_review_rate", "negative_review_rate",
    "avg_sentiment_score", "avg_helpful_ratio", "verified_review_rate",
    "genre_diversity", "avg_imdb_watched", "avg_release_year", "netflix_original_rate",
    "engagement_score", "satisfaction_score", "search_frustration_score",
]


class ChurnDataset(Dataset):
    def __init__(self, tabular_num, tabular_cat, sequences, labels):
        self.tabular_num = torch.tensor(tabular_num, dtype=torch.float32)
        self.tabular_cat = torch.tensor(tabular_cat, dtype=torch.long)
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.tabular_num[idx],
            self.tabular_cat[idx],
            self.sequences[idx],
            self.labels[idx],
        )


class TabularEncoder(nn.Module):
    def __init__(self, num_features, cat_cardinalities, embed_dim=8):
        super().__init__()
        self.embeddings = nn.ModuleDict()
        total_cat_dim = 0
        self._cat_names = []
        self._cat_dims = []

        for name, card in cat_cardinalities.items():
            dim = min(embed_dim, max(4, card // 2))
            self.embeddings[name] = nn.Embedding(card, dim)
            total_cat_dim += dim
            self._cat_names.append(name)
            self._cat_dims.append(dim)

        input_dim = num_features + total_cat_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.3),
        )

    def forward(self, num_x, cat_x):
        cat_embeds = []
        for i, name in enumerate(self._cat_names):
            cat_embeds.append(self.embeddings[name](cat_x[:, i]))

        if cat_embeds:
            cat_embed = torch.cat(cat_embeds, dim=1)
            x = torch.cat([num_x, cat_embed], dim=1)
        else:
            x = num_x

        return self.net(x)


class SequenceEncoder(nn.Module):
    def __init__(self, seq_features, d_model=32):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Linear(seq_features, d_model),
            nn.LayerNorm(d_model),
        )

        self.lstm = nn.LSTM(
            d_model, d_model, num_layers=1, batch_first=True,
            bidirectional=True,
        )

        self.attn_w = nn.Linear(d_model * 2, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.proj(x)
        lstm_out, _ = self.lstm(x)

        attn_scores = self.attn_w(lstm_out).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        pooled = (lstm_out * attn_weights.unsqueeze(-1)).sum(dim=1)

        return self.dropout(pooled)


class ChurnModel(nn.Module):
    def __init__(self, num_features, cat_cardinalities, seq_features):
        super().__init__()
        self.tab_encoder = TabularEncoder(num_features, cat_cardinalities, embed_dim=8)
        self.seq_encoder = SequenceEncoder(seq_features, d_model=32)

        fusion_dim = 32 + 32 * 2

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(48, 24),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(24, 1),
        )

    def forward(self, num_x, cat_x, seq_x):
        tab_out = self.tab_encoder(num_x, cat_x)
        seq_out = self.seq_encoder(seq_x)
        fused = torch.cat([tab_out, seq_out], dim=1)
        return self.head(fused).squeeze(-1)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for num_x, cat_x, seq_x, labels in loader:
        num_x, cat_x, seq_x, labels = (
            num_x.to(device), cat_x.to(device), seq_x.to(device), labels.to(device)
        )

        optimizer.zero_grad()
        logits = model(num_x, cat_x, seq_x)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        all_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / len(all_labels), all_preds, all_labels


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    for num_x, cat_x, seq_x, labels in loader:
        num_x, cat_x, seq_x = num_x.to(device), cat_x.to(device), seq_x.to(device)
        logits = model(num_x, cat_x, seq_x)
        all_preds.extend(torch.sigmoid(logits).cpu().numpy())
        all_labels.extend(labels.numpy())

    return all_preds, all_labels


def train_model(model, train_loader, val_loader, device, run_seed):
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)

    neg = sum(1 for _, _, _, l in train_loader.dataset if l == 0)
    pos = len(train_loader.dataset) - neg
    pw = torch.tensor(neg / (pos + 1e-6), dtype=torch.float32).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6
    )

    best_auc = 0
    best_state = None
    patience = 0
    history = {"train_loss": [], "val_auc": [], "val_ap": []}

    for epoch in range(EPOCHS):
        train_loss, _, _ = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        val_preds, val_labels = evaluate(model, val_loader, device)
        val_auc = roc_auc_score(val_labels, val_preds)
        val_ap = average_precision_score(val_labels, val_preds)

        history["train_loss"].append(train_loss)
        history["val_auc"].append(val_auc)
        history["val_ap"].append(val_ap)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS} | loss={train_loss:.4f} | auc={val_auc:.4f} | ap={val_ap:.4f}")

        if patience >= 30:
            print(f"  Early stop at epoch {epoch+1}")
            break

    if best_state:
        model.load_state_dict(best_state)

    return model, best_auc, history


def main():
    print("=" * 60)
    print("CHURN PREDICTION — Hybrid BiLSTM + MLP (PyTorch)")
    print("=" * 60)

    print("\n[1/7] Loading data...")
    users, movies, watch, reviews, search, rec = load_data()
    print(f"  users={len(users)}, watch={len(watch)}, search={len(search)}")
    print(f"  rec={len(rec)}, reviews={len(reviews)}, movies={len(movies)}")

    print("\n[2/7] Building target...")
    users = build_target(users, watch, search)
    print(f"  Churn rate: {users['churn'].mean():.4f} ({users['churn'].sum()}/{len(users)})")

    print("\n[3/7] Building tabular features...")
    tab_df = build_tabular_features(users, watch, search, rec, reviews, movies)
    print(f"  Shape: {tab_df.shape}")

    print("\n[4/7] Building sequence features (1 per user)...")
    events, feature_cols = build_sequence_features(watch, search, rec, reviews)
    X_seq, y_seq, uid_list = build_sequences_one_per_user(events, feature_cols, users)
    print(f"  Users with sequences: {len(uid_list)}, Seq shape: {X_seq.shape}")

    print("\n[5/7] Preparing features...")
    tab_user = tab_df.set_index("user_id")

    tab_num_list = []
    for uid in uid_list:
        if uid in tab_user.index:
            row = tab_user.loc[uid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            tab_num_list.append(row[NUM_COLS].values.astype(np.float32))
        else:
            tab_num_list.append(np.zeros(len(NUM_COLS), dtype=np.float32))
    tab_num = np.array(tab_num_list)

    active_cat_cols = [c for c in CAT_COLS if c in tab_df.columns]
    encoders = {}
    cardinalities = {}

    for col in active_cat_cols:
        le = LabelEncoder()
        vals = tab_df[col].fillna("missing").astype(str)
        tab_df[col + "_idx"] = le.fit_transform(vals)
        encoders[col] = le
        cardinalities[col] = len(le.classes_)

    encoded_cat_cols = [c + "_idx" for c in active_cat_cols]
    tab_cat_df = tab_df.set_index("user_id")

    tab_cat_list = []
    for uid in uid_list:
        if uid in tab_cat_df.index:
            row = tab_cat_df.loc[uid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            tab_cat_list.append(row[encoded_cat_cols].values.astype(np.int64))
        else:
            tab_cat_list.append(np.zeros(len(encoded_cat_cols), dtype=np.int64))
    tab_cat = np.array(tab_cat_list)

    y = y_seq.copy()

    print(f"  Num features: {len(NUM_COLS)}, Cat features: {len(active_cat_cols)}")
    print(f"  Seq features: {len(feature_cols)}, Seq len: {SEQ_LEN}")
    print(f"  Cardinalities: {cardinalities}")

    print("\n[6/7] Train/val split (by user, stratified)...")
    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED,
        stratify=y, shuffle=True,
    )

    X_train_num, X_val_num = tab_num[train_idx], tab_num[val_idx]
    X_train_cat, X_val_cat = tab_cat[train_idx], tab_cat[val_idx]
    X_train_seq, X_val_seq = X_seq[train_idx], X_seq[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    print(f"  Train: {len(y_train)} (churn={y_train.mean():.3f}), Val: {len(y_val)} (churn={y_val.mean():.3f})")

    scaler_num = StandardScaler()
    X_train_num = scaler_num.fit_transform(X_train_num)
    X_val_num = scaler_num.transform(X_val_num)

    scaler_seq = StandardScaler()
    X_train_seq_flat = X_train_seq.reshape(-1, X_train_seq.shape[-1])
    X_val_seq_flat = X_val_seq.reshape(-1, X_val_seq.shape[-1])
    X_train_seq = scaler_seq.fit_transform(X_train_seq_flat).reshape(X_train_seq.shape)
    X_val_seq = scaler_seq.transform(X_val_seq_flat).reshape(X_val_seq.shape)

    train_dataset = ChurnDataset(X_train_num, X_train_cat, X_train_seq, y_train)
    val_dataset = ChurnDataset(X_val_num, X_val_cat, X_val_seq, y_val)

    class_counts = np.bincount(y_train)
    sample_weights = 1.0 / class_counts[y_train]
    sample_weights = torch.from_numpy(sample_weights).double()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("\n[7/7] Training multi-run ensemble...")
    all_aucs = []
    all_aps = []
    all_histories = []
    best_global_auc = 0
    best_model_state = None

    for run in range(NUM_RUNS):
        print(f"\n--- Run {run + 1}/{NUM_RUNS} ---")
        run_seed = SEED + run * 137

        model = ChurnModel(
            num_features=len(NUM_COLS),
            cat_cardinalities=cardinalities,
            seq_features=len(feature_cols),
        ).to(DEVICE)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")

        model, val_auc, history = train_model(
            model, train_loader, val_loader, DEVICE, run_seed
        )

        all_aucs.append(val_auc)
        all_aps.append(history["val_ap"][-1])
        all_histories.append(history)
        print(f"  Best val AUC: {val_auc:.4f}")

        if val_auc > best_global_auc:
            best_global_auc = val_auc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"  AUC:  {np.mean(all_aucs):.4f} +/- {np.std(all_aucs):.4f}")
    print(f"  AP:   {np.mean(all_aps):.4f} +/- {np.std(all_aps):.4f}")
    print(f"  Best single AUC: {best_global_auc:.4f}")

    if best_model_state is not None:
        torch.save(best_model_state, DATA_DIR / "best_churn_model.pt")
        print(f"  Model saved to {DATA_DIR / 'best_churn_model.pt'}")

    best_model = ChurnModel(
        num_features=len(NUM_COLS),
        cat_cardinalities=cardinalities,
        seq_features=len(feature_cols),
    ).to(DEVICE)
    best_model.load_state_dict(best_model_state)

    val_preds, val_labels = evaluate(best_model, val_loader, DEVICE)
    val_auc = roc_auc_score(val_labels, val_preds)
    val_ap = average_precision_score(val_labels, val_preds)

    print(f"\n  Final Val AUC: {val_auc:.4f}, AP: {val_ap:.4f}")

    optimal_thresh = 0.5
    best_f1 = 0
    for t in np.arange(0.1, 0.9, 0.01):
        preds_bin = (np.array(val_preds) > t).astype(int)
        tn, fp, fn, tp = confusion_matrix(val_labels, preds_bin).ravel()
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            optimal_thresh = t

    val_preds_bin = (np.array(val_preds) > optimal_thresh).astype(int)
    print(f"\n  Optimal threshold: {optimal_thresh:.2f} (F1={best_f1:.4f})")
    print(f"\n{classification_report(val_labels, val_preds_bin, digits=4)}")
    print(f"Confusion Matrix:\n{confusion_matrix(val_labels, val_preds_bin)}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for hist in all_histories:
            axes[0].plot(hist["train_loss"], alpha=0.3, color="steelblue")
            axes[0].plot(hist["val_auc"], alpha=0.3, color="darkorange")

        axes[0].set_title("Training curves")
        axes[0].legend(["train_loss", "val_auc"])
        axes[0].set_xlabel("Epoch")
        axes[0].grid(True, alpha=0.3)

        precision, recall, _ = precision_recall_curve(val_labels, val_preds)
        axes[1].plot(recall, precision, color="darkorange", lw=2)
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].set_title(f"PR Curve (AP={val_ap:.4f})")
        axes[1].grid(True, alpha=0.3)

        axes[2].bar(range(1, NUM_RUNS + 1), all_aucs, color="steelblue")
        axes[2].axhline(y=np.mean(all_aucs), color="red", linestyle="--",
                        label=f"Mean={np.mean(all_aucs):.4f}")
        axes[2].set_xlabel("Run")
        axes[2].set_ylabel("AUC")
        axes[2].set_title("AUC per run")
        axes[2].legend()

        plt.tight_layout()
        plt.savefig(DATA_DIR / "churn_hybrid_results.png", dpi=150)
        print(f"\nPlots saved to {DATA_DIR / 'churn_hybrid_results.png'}")
    except ImportError:
        pass

    return best_global_auc


if __name__ == "__main__":
    main()
