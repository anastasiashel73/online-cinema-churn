import numpy as np
import pandas as pd
import random
import warnings
import json
from pathlib import Path
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

OUT = Path(__file__).parent / "generated"
OUT.mkdir(exist_ok=True)

N_USERS = 5000
N_MOVIES = 1000
SNAPSHOT = "2025-12-31"
TARGET_CHURN = 0.03
LABEL_NOISE = 0.20

GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Sci-Fi",
    "Horror", "Romance", "Documentary", "Animation", "Biography",
    "Crime", "Fantasy", "Adventure", "Family", "War",
    "Western", "Mystery", "Sport", "Music", "History",
]
CONTENT_TYPES = ["Movie", "TV Series", "Limited Series", "Stand-up Comedy"]
PLANS = ["Basic", "Standard", "Premium", "Premium+"]
DEVICES = ["Mobile", "Desktop", "Laptop", "Tablet", "Smart TV", "Gaming Console"]
GENDERS = ["Male", "Female", "Other", "Prefer not to say"]
COUNTRIES = ["USA", "Canada"]
STATES_US = [
    "California", "Texas", "New York", "Florida", "Illinois",
    "Pennsylvania", "Ohio", "Georgia", "Michigan", "North Carolina",
    "New Jersey", "Virginia", "Washington", "Arizona", "Massachusetts",
]
STATES_CA = [
    "Ontario", "Quebec", "British Columbia", "Alberta",
    "Manitoba", "Saskatchewan", "New Brunswick",
]
LANGUAGES = ["English", "Spanish", "French", "Japanese", "Korean", "Italian", "German"]
RATINGS_CONTENT = ["G", "PG", "PG-13", "R", "NC-17", "TV-Y", "TV-Y7", "TV-G", "TV-PG", "TV-14", "TV-MA"]

FIRST_NAMES = [
    "James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael",
    "Linda", "David", "Elizabeth", "William", "Barbara", "Richard", "Susan",
    "Joseph", "Jessica", "Thomas", "Sarah", "Christopher", "Karen",
    "Charles", "Lisa", "Daniel", "Nancy", "Matthew", "Betty", "Anthony",
    "Margaret", "Mark", "Sandra",
]
LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez",
    "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark",
    "Ramirez", "Lewis", "Robinson",
]
REVIEW_TEXTS_POSITIVE = [
    "Amazing show! Couldn't stop watching.",
    "Outstanding direction and screenplay.",
    "One of the best series I've ever watched. Highly recommend!",
    "Brilliant performance by the cast. Must watch!",
    "Perfect blend of drama and action.",
    "This movie exceeded my expectations.",
    "This series is a masterpiece!",
    "Fantastic cinematography and plot twists.",
    "Absolutely loved it. Will watch again!",
    "Great storytelling from start to finish.",
]
REVIEW_TEXTS_NEGATIVE = [
    "Not worth the time. Very predictable.",
    "Waste of time. Poor character development.",
    "Could have been much better.",
    "Disappointing. The ending was weak.",
    "Boring and slow. Wouldn't recommend.",
    "The plot made no sense.",
    "Terrible acting and weak script.",
]
REVIEW_TEXTS_NEUTRAL = [
    "Mixed feelings about this one.",
    "Okay for a one-time watch.",
    "Average movie. Some good moments.",
    "Decent watch but forgettable.",
    "It's fine for background watching.",
    "Watchable but predictable.",
    "Not bad, not great either.",
]
SEARCH_QUERIES = [
    "action movies", "comedy shows", "drama series", "thriller movies",
    "new releases", "documentaries", "romantic comedies", "sci-fi movies",
    "horror movies", "superhero movies", "classic movies", "biographies",
    "netflix originals", "stand up comedy", "family movies",
    "cooking shows", "travel documentaries", "crime series",
    "halloween movies", "christmas movies", "movies based on true stories",
    "music documentaries", "shows with strong female leads", "war movies",
]


def generate_movies():
    print("  Generating movies...")
    rows = []
    for i in range(N_MOVIES):
        ct = np.random.choice(CONTENT_TYPES, p=[0.5, 0.25, 0.1, 0.15])
        g1 = np.random.choice(GENRES)
        g2 = np.random.choice([g for g in GENRES if g != g1]) if np.random.random() > 0.4 else None
        is_series = ct in ["TV Series", "Limited Series"]

        duration = np.random.choice([
            np.random.uniform(90, 180),
            np.random.uniform(20, 80),
        ], p=[0.7 if not is_series else 0.3, 0.3 if not is_series else 0.7])

        imdb = round(np.clip(np.random.normal(6.5, 2.0), 1.0, 10.0), 1)
        release_year = np.random.randint(1990, 2026)
        is_original = np.random.random() < 0.3
        added = (
            datetime(2025, 12, 31) - timedelta(days=np.random.randint(0, 1800))
        ).strftime("%Y-%m-%d")

        rows.append({
            "movie_id": f"movie_{i+1:04d}",
            "title": f"{' '.join(np.random.choice(FIRST_NAMES, 2)).title()} {np.random.choice(['Story', 'Legend', 'Quest', 'Night', 'Dream', 'Empire', 'Battle', 'Warrior', 'Fire', 'Dragon', 'Kingdom', 'Mystery', 'Last', 'Dark', 'Bright', 'Storm', 'Shadow', 'Phantom', 'Rise', 'Crown'])}",
            "content_type": ct,
            "genre_primary": g1,
            "genre_secondary": g2,
            "release_year": release_year,
            "duration_minutes": round(duration, 1),
            "rating": np.random.choice(RATINGS_CONTENT),
            "language": np.random.choice(LANGUAGES, p=[0.6, 0.15, 0.08, 0.07, 0.05, 0.03, 0.02]),
            "country_of_origin": np.random.choice(["USA", "UK", "Canada", "Japan", "South Korea", "France", "Germany", "India"], p=[0.5, 0.15, 0.1, 0.07, 0.06, 0.04, 0.04, 0.04]),
            "imdb_rating": imdb if np.random.random() > 0.3 else None,
            "production_budget": round(np.random.lognormal(14, 1.5)) if np.random.random() > 0.4 and not is_series else None,
            "box_office_revenue": round(np.random.lognormal(15, 2)) if np.random.random() > 0.5 and not is_series else None,
            "number_of_seasons": np.random.randint(1, 15) if is_series else None,
            "number_of_episodes": np.random.randint(6, 200) if is_series else None,
            "is_netflix_original": is_original,
            "added_to_platform": added,
            "content_warning": np.random.random() < 0.3,
        })

    return pd.DataFrame(rows)


def generate_users_and_behavior(movies_df):
    print("  Generating users with realistic churn patterns...")

    user_profiles = []
    churn_indices = set(np.random.choice(N_USERS, size=int(N_USERS * TARGET_CHURN), replace=False))

    for i in range(N_USERS):
        uid = f"user_{i+1:05d}"
        is_churned = i in churn_indices

        if np.random.random() < LABEL_NOISE:
            is_churned = not is_churned

        if is_churned:
            plan = np.random.choice(PLANS, p=[0.24, 0.34, 0.28, 0.14])
        else:
            plan = np.random.choice(PLANS, p=[0.18, 0.35, 0.32, 0.15])

        plan_rank = {"Basic": 0, "Standard": 1, "Premium": 2, "Premium+": 3}[plan]

        if is_churned:
            age = int(np.clip(np.random.normal(32, 13), 12, 65))
        else:
            age = int(np.clip(np.random.normal(36, 14), 18, 75))

        if np.random.random() < 0.04:
            age = np.nan

        country = np.random.choice(COUNTRIES, p=[0.70, 0.30])
        state = np.random.choice(STATES_US if country == "USA" else STATES_CA)
        city = f"{np.random.choice(['North', 'South', 'East', 'West', 'New', 'Old'])} {np.random.choice(LAST_NAMES[:15])}{'ville' if np.random.random() > 0.5 else 'burg' if np.random.random() > 0.5 else 'town'}"

        gender = np.random.choice(GENDERS, p=[0.40, 0.38, 0.12, 0.10])
        if np.random.random() < 0.03:
            gender = None

        device = np.random.choice(DEVICES)
        household = int(np.clip(np.random.lognormal(0.3, 0.5), 1, 8))
        if np.random.random() < 0.02:
            household = np.nan

        spend_map = {"Basic": 9.99, "Standard": 15.49, "Premium": 22.99, "Premium+": 29.99}
        base_spend = spend_map[plan]
        if is_churned:
            monthly_spend = round(base_spend * np.clip(np.random.normal(0.95, 0.15), 0.4, 1.8), 2)
        else:
            monthly_spend = round(base_spend * np.clip(np.random.normal(1.05, 0.15), 0.5, 2.0), 2)
        if np.random.random() < 0.03:
            monthly_spend = np.nan

        if is_churned:
            tenure_days = np.random.randint(60, 800)
        else:
            tenure_days = np.random.randint(90, 1000)

        sub_start = datetime(2025, 12, 31) - timedelta(days=tenure_days)
        created = datetime(2025, 12, 31) - timedelta(days=np.random.randint(tenure_days, tenure_days + 365))

        # ── Subscription lifecycle ──────────────────────────────────────────
        SNAPSHOT_DT = datetime(2025, 12, 31)
        BILLING_CYCLE = 30  # дней в расчётном периоде

        n_cycles = tenure_days // BILLING_CYCLE

        if is_churned:
            # Дата деактивации = последняя дата списания до SNAPSHOT
            deactivation_date = sub_start + timedelta(days=max(1, n_cycles) * BILLING_CYCLE)
            # Если почему-то вышло за SNAPSHOT — сдвигаем назад
            while deactivation_date > SNAPSHOT_DT and n_cycles > 1:
                n_cycles -= 1
                deactivation_date = sub_start + timedelta(days=n_cycles * BILLING_CYCLE)

            if np.random.random() < 0.60:
                # Ручная отмена: пользователь нажал кнопку за 1–45 дней до деактивации
                lead_days = np.random.randint(1, 46)
                cancel_date = deactivation_date - timedelta(days=lead_days)
                if cancel_date < sub_start:
                    cancel_date = sub_start + timedelta(days=1)
                subscription_cancel_date = cancel_date.strftime("%Y-%m-%d")
                cancellation_type = "manual"
            else:
                # Неоплата: автопродление не прошло, подписка деактивирована платёжной системой
                subscription_cancel_date = None
                cancellation_type = "payment_failure"

            subscription_deactivation_date = deactivation_date.strftime("%Y-%m-%d")
            in_grace_period = False
            grace_days_remaining = 0

        else:
            # Следующая дата списания (конец текущего оплаченного периода)
            next_billing = sub_start + timedelta(days=(n_cycles + 1) * BILLING_CYCLE)
            if next_billing <= SNAPSHOT_DT:
                next_billing = sub_start + timedelta(days=(n_cycles + 2) * BILLING_CYCLE)

            if np.random.random() < 0.10:
                # Отменил руками, но подписка ещё действует (льготный период)
                days_left = (next_billing - SNAPSHOT_DT).days
                cancel_ago = np.random.randint(1, max(2, min(45, days_left + 1)))
                cancel_date = SNAPSHOT_DT - timedelta(days=cancel_ago)
                if cancel_date < sub_start:
                    cancel_date = sub_start + timedelta(days=1)
                subscription_cancel_date = cancel_date.strftime("%Y-%m-%d")
                subscription_deactivation_date = next_billing.strftime("%Y-%m-%d")
                cancellation_type = "manual"
                in_grace_period = True
                grace_days_remaining = days_left
            else:
                # Полностью активен, деактивации нет
                subscription_cancel_date = None
                subscription_deactivation_date = None
                cancellation_type = None
                in_grace_period = False
                grace_days_remaining = 0
        # ───────────────────────────────────────────────────────────────────

        if is_churned:
            engagement_trend = np.random.normal(-0.05, 0.55)
            n_sessions = int(np.clip(np.random.normal(27, 20), 2, 70))
            avg_watch_dur = np.clip(np.random.normal(54, 33), 5, 180)
            completion_rate = np.clip(np.random.normal(0.43, 0.23), 0.05, 0.88)
            stop_rate = np.clip(np.random.normal(0.36, 0.19), 0.08, 0.80)
            avg_progress = np.clip(np.random.normal(47, 24), 3, 88)
            early_drop_rate = np.clip(np.random.normal(0.26, 0.17), 0.02, 0.72)
            series_abandon_rate = np.clip(np.random.normal(0.35, 0.20), 0.05, 0.82)
            n_searches = int(np.clip(np.random.normal(6, 5), 0, 24))
            no_click_rate = np.clip(np.random.normal(0.38, 0.18), 0.05, 0.82)
            search_to_watch_ratio = np.clip(np.random.normal(0.30, 0.19), 0.03, 0.80)
            n_recs = int(np.clip(np.random.normal(6, 4), 0, 16))
            rec_ctr = np.clip(np.random.normal(0.20, 0.13), 0.02, 0.52)
            rec_ignore_streak = int(np.clip(np.random.normal(2.5, 2.2), 0, 9))
            binge_ratio = np.clip(np.random.normal(0.22, 0.14), 0.0, 0.65)
            weekend_engagement_ratio = np.clip(np.random.normal(0.37, 0.16), 0.05, 0.72)
            rewatch_rate = np.clip(np.random.normal(0.08, 0.06), 0.0, 0.30)
            genre_hop_rate = np.clip(np.random.normal(0.44, 0.19), 0.08, 0.82)
            n_reviews = int(np.clip(np.random.exponential(0.70), 0, 6))
            avg_rating = np.clip(np.random.normal(3.25, 1.0), 1, 5) if n_reviews > 0 else 3.0
            negative_rate = np.clip(np.random.normal(0.23, 0.18), 0, 1) if n_reviews > 0 else 0.18
            peak_hour_spread = np.clip(np.random.normal(5.2, 3), 1, 12)
        else:
            engagement_trend = np.random.normal(0.08, 0.52)
            n_sessions = int(np.clip(np.random.normal(28, 20), 3, 75))
            avg_watch_dur = np.clip(np.random.normal(57, 32), 10, 180)
            completion_rate = np.clip(np.random.normal(0.48, 0.23), 0.10, 0.92)
            stop_rate = np.clip(np.random.normal(0.33, 0.18), 0.05, 0.68)
            avg_progress = np.clip(np.random.normal(50, 23), 8, 92)
            early_drop_rate = np.clip(np.random.normal(0.21, 0.15), 0.02, 0.60)
            series_abandon_rate = np.clip(np.random.normal(0.28, 0.18), 0.05, 0.70)
            n_searches = int(np.clip(np.random.normal(5, 4), 0, 20))
            no_click_rate = np.clip(np.random.normal(0.33, 0.16), 0.05, 0.72)
            search_to_watch_ratio = np.clip(np.random.normal(0.24, 0.16), 0.02, 0.62)
            n_recs = int(np.clip(np.random.normal(6, 4), 0, 18))
            rec_ctr = np.clip(np.random.normal(0.24, 0.14), 0.03, 0.58)
            rec_ignore_streak = int(np.clip(np.random.normal(1.8, 1.7), 0, 7))
            binge_ratio = np.clip(np.random.normal(0.25, 0.15), 0.0, 0.70)
            weekend_engagement_ratio = np.clip(np.random.normal(0.39, 0.16), 0.10, 0.76)
            rewatch_rate = np.clip(np.random.normal(0.10, 0.07), 0.0, 0.32)
            genre_hop_rate = np.clip(np.random.normal(0.39, 0.18), 0.05, 0.75)
            n_reviews = int(np.clip(np.random.exponential(0.85), 0, 8))
            avg_rating = np.clip(np.random.normal(3.45, 0.92), 1, 5) if n_reviews > 0 else 3.0
            negative_rate = np.clip(np.random.normal(0.18, 0.16), 0, 1) if n_reviews > 0 else 0.14
            peak_hour_spread = np.clip(np.random.normal(4.6, 2.6), 1, 11)

        declining_engagement = float(engagement_trend < -0.3)
        sessions_per_day = n_sessions / max(1, min(365, tenure_days))

        is_active = not is_churned
        email_domain = np.random.choice(["example.com", "example.net", "example.org"])
        email = f"{np.random.choice(FIRST_NAMES).lower()}{np.random.randint(1,999)}@{email_domain}"

        user_profiles.append({
            "user_id": uid,
            "email": email,
            "first_name": np.random.choice(FIRST_NAMES),
            "last_name": np.random.choice(LAST_NAMES),
            "age": age,
            "gender": gender,
            "country": country,
            "state_province": state,
            "city": city,
            "subscription_plan": plan,
            "subscription_start_date": sub_start.strftime("%Y-%m-%d"),
            "subscription_cancel_date": subscription_cancel_date,
            "subscription_deactivation_date": subscription_deactivation_date,
            "cancellation_type": cancellation_type,
            "is_active": is_active,
            "monthly_spend": monthly_spend if not np.isnan(monthly_spend) else None,
            "primary_device": device,
            "household_size": household if not np.isnan(household) else None,
            "created_at": created.strftime("%Y-%m-%d %H:%M:%S"),
            "churn": int(is_churned),
            "_will_churn": is_churned,
            "_in_grace_period": in_grace_period,
            "_grace_days_remaining": grace_days_remaining,
            "_engagement_trend": engagement_trend,
            "_n_sessions": n_sessions,
            "_avg_watch_dur": avg_watch_dur,
            "_completion_rate": completion_rate,
            "_stop_rate": stop_rate,
            "_avg_progress": avg_progress,
            "_early_drop_rate": early_drop_rate,
            "_series_abandon_rate": series_abandon_rate,
            "_n_searches": n_searches,
            "_no_click_rate": no_click_rate,
            "_search_to_watch_ratio": search_to_watch_ratio,
            "_n_recs": n_recs,
            "_rec_ctr": rec_ctr,
            "_rec_ignore_streak": rec_ignore_streak,
            "_binge_ratio": binge_ratio,
            "_weekend_engagement_ratio": weekend_engagement_ratio,
            "_rewatch_rate": rewatch_rate,
            "_genre_hop_rate": genre_hop_rate,
            "_n_reviews": n_reviews,
            "_avg_rating": avg_rating,
            "_negative_rate": negative_rate,
            "_peak_hour_spread": peak_hour_spread,
            "_sessions_per_day": sessions_per_day,
        })

    return pd.DataFrame(user_profiles)


def generate_watch_history(users_df, movies_df):
    print("  Generating watch history...")
    rows = []
    session_counter = 0

    for _, user in users_df.iterrows():
        uid = user["user_id"]
        sub_start = pd.Timestamp(user["subscription_start_date"])
        will_churn = user["_will_churn"]
        trend = user["_engagement_trend"]
        n_sessions = int(user["_n_sessions"])
        avg_dur = user["_avg_watch_dur"]
        comp_rate = user["_completion_rate"]
        stop_rate = user["_stop_rate"]
        avg_prog = user["_avg_progress"]
        early_drop = user["_early_drop_rate"]
        series_abandon = user["_series_abandon_rate"]
        binge = user["_binge_ratio"]
        weekend_ratio = user["_weekend_engagement_ratio"]
        rewatch = user["_rewatch_rate"]
        in_grace = user.get("_in_grace_period", False)
        grace_days = int(user.get("_grace_days_remaining", 0))

        date_range_days = (pd.Timestamp(SNAPSHOT) - sub_start).days

        raw_dates = []
        for _ in range(n_sessions):
            d = sub_start + timedelta(days=np.random.randint(0, max(1, date_range_days)))
            if np.random.random() < weekend_ratio:
                while d.weekday() < 5:
                    d = sub_start + timedelta(days=np.random.randint(0, max(1, date_range_days)))
            raw_dates.append(d)

        session_dates = sorted(raw_dates)

        prev_movie = None
        for si, watch_date in enumerate(session_dates):
            session_counter += 1

            progress_frac = si / max(1, len(session_dates) - 1)

            if will_churn:
                time_factor = 1.0 - progress_frac * 0.3 + trend * progress_frac * 0.5
            else:
                time_factor = 1.0 + trend * progress_frac * 0.2

            time_factor = np.clip(time_factor, 0.1, 1.5)

            actual_dur = np.clip(avg_dur * time_factor + np.random.normal(0, 12), 3, 500)

            if np.random.random() < early_drop and will_churn:
                actual_dur = np.clip(actual_dur * np.random.uniform(0.08, 0.25), 2, 30)
                actual_prog = np.clip(np.random.uniform(1, 15), 1, 20)
            elif np.random.random() < series_abandon and will_churn:
                actual_prog = np.clip(avg_prog * time_factor * np.random.uniform(0.3, 0.6), 3, 50)
            else:
                actual_prog = np.clip(avg_prog * time_factor + np.random.normal(0, 10), 2, 100)

            r = np.random.random()
            if actual_prog < 20 and will_churn and np.random.random() < early_drop:
                action = "stopped"
            elif r < comp_rate:
                action = "completed"
            elif r < comp_rate + stop_rate * 0.6:
                action = "stopped"
            elif r < comp_rate + stop_rate:
                action = "paused"
            else:
                action = "started"

            if np.random.random() < rewatch and prev_movie is not None:
                movie_id = prev_movie
            else:
                movie_id = np.random.choice(movies_df["movie_id"].values)
            prev_movie = movie_id

            device_type = user["primary_device"]
            if np.random.random() < 0.15:
                device_type = np.random.choice([d for d in DEVICES if d != device_type])

            quality = np.random.choice(["HD", "SD", "4K", "Ultra HD"], p=[0.4, 0.2, 0.3, 0.1])
            loc = user["country"]
            is_download = np.random.random() < 0.08
            user_rating = np.random.choice([None, 1, 2, 3, 4, 5], p=[0.7, 0.03, 0.04, 0.08, 0.08, 0.07])

            rows.append({
                "session_id": f"session_{session_counter:06d}",
                "user_id": uid,
                "movie_id": movie_id,
                "watch_date": watch_date.strftime("%Y-%m-%d"),
                "device_type": device_type,
                "watch_duration_minutes": round(actual_dur, 1),
                "progress_percentage": round(actual_prog, 1),
                "action": action,
                "quality": quality,
                "location_country": loc,
                "is_download": is_download,
                "user_rating": user_rating,
            })

        # ── Льготный период: пользователь отменил подписку, но ещё досматривает
        # Поведение: смотрит интенсивно, высокая досматриваемость, почти нет поиска
        if in_grace and grace_days > 0:
            cancel_date_ts = pd.Timestamp(user["subscription_cancel_date"])
            # Дней между cancel_date и SNAPSHOT — это окно наблюдения в льготном периоде
            observed_grace_days = (pd.Timestamp(SNAPSHOT) - cancel_date_ts).days
            if observed_grace_days < 1:
                observed_grace_days = 1
            # Примерно 1 сессия в день во время льготного периода
            n_grace = int(np.clip(np.random.normal(observed_grace_days * 0.9, 1.5), 1, observed_grace_days * 2))
            for _ in range(n_grace):
                session_counter += 1
                days_offset = np.random.randint(0, max(1, observed_grace_days))
                grace_watch_date = cancel_date_ts + timedelta(days=days_offset)
                if grace_watch_date > pd.Timestamp(SNAPSHOT):
                    grace_watch_date = pd.Timestamp(SNAPSHOT)
                # Бинджинг: долгие сессии, высокий прогресс, завершает просмотр
                g_dur = np.clip(np.random.normal(avg_dur * 1.3, 15), 20, 300)
                g_prog = np.clip(np.random.normal(75, 15), 40, 100)
                g_action = np.random.choice(
                    ["completed", "paused", "stopped"],
                    p=[0.65, 0.25, 0.10],
                )
                # Скачивает — хочет посмотреть и после деактивации
                g_download = np.random.random() < 0.25
                rows.append({
                    "session_id": f"session_{session_counter:06d}",
                    "user_id": uid,
                    "movie_id": np.random.choice(movies_df["movie_id"].values),
                    "watch_date": grace_watch_date.strftime("%Y-%m-%d"),
                    "device_type": user["primary_device"],
                    "watch_duration_minutes": round(g_dur, 1),
                    "progress_percentage": round(g_prog, 1),
                    "action": g_action,
                    "quality": "HD",
                    "location_country": user["country"],
                    "is_download": g_download,
                    "user_rating": None,
                })
        # ──────────────────────────────────────────────────────────────────

    return pd.DataFrame(rows)


def generate_search_logs(users_df):
    print("  Generating search logs...")
    rows = []
    counter = 0

    for _, user in users_df.iterrows():
        n = int(user["_n_searches"])
        no_click_rate = user["_no_click_rate"]
        search_to_watch = user.get("_search_to_watch_ratio", 0.3)
        uid = user["user_id"]

        for _ in range(n):
            counter += 1
            days_ago = np.random.randint(0, 365)
            search_date = (pd.Timestamp(SNAPSHOT) - timedelta(days=days_ago)).strftime("%Y-%m-%d")

            query = np.random.choice(SEARCH_QUERIES)
            if no_click_rate > 0.5:
                results = int(np.clip(np.random.lognormal(2.5, 1.0), 1, 40))
            else:
                results = int(np.clip(np.random.lognormal(3.5, 0.8), 5, 100))

            device = user["primary_device"]
            if np.random.random() < 0.2:
                device = np.random.choice([d for d in DEVICES if d != device])

            if no_click_rate > 0.4:
                duration = round(np.clip(np.random.lognormal(3.0, 1.2), 5, 180), 1)
            else:
                duration = round(np.clip(np.random.lognormal(2.5, 1), 1, 120), 1)

            has_typo = np.random.random() < (0.30 if no_click_rate > 0.5 else 0.15)
            used_filters = np.random.random() < (0.15 if no_click_rate > 0.5 else 0.35)

            clicked_pos = None if np.random.random() < no_click_rate else int(np.clip(np.random.lognormal(1, 0.8), 1, 20))

            rows.append({
                "search_id": f"search_{counter:06d}",
                "user_id": uid,
                "search_query": query,
                "search_date": search_date,
                "results_returned": results,
                "clicked_result_position": clicked_pos,
                "device_type": device,
                "search_duration_seconds": duration,
                "had_typo": has_typo,
                "used_filters": used_filters,
                "location_country": user["country"],
            })

    return pd.DataFrame(rows)


def generate_recommendation_logs(users_df, movies_df):
    print("  Generating recommendation logs...")
    rows = []
    counter = 0

    for _, user in users_df.iterrows():
        n = int(user["_n_recs"])
        ctr = user["_rec_ctr"]
        ignore_streak = int(user.get("_rec_ignore_streak", 0))
        uid = user["user_id"]

        streak_counter = 0
        for _ in range(n):
            counter += 1
            days_ago = np.random.randint(0, 365)
            rec_date = (pd.Timestamp(SNAPSHOT) - timedelta(days=days_ago)).strftime("%Y-%m-%d")

            rec_type = np.random.choice(
                ["personalized", "genre_based", "trending", "similar_users", "new_releases"],
                p=[0.35, 0.25, 0.2, 0.1, 0.1],
            )
            score = round(np.clip(np.random.beta(3, 3), 0.05, 0.99), 3)

            if streak_counter < ignore_streak:
                clicked = False
                streak_counter += 1
            else:
                clicked = np.random.random() < ctr
                if clicked:
                    streak_counter = 0
                else:
                    streak_counter += 1

            position = int(np.clip(np.random.uniform(1, 20), 1, 20))
            device = user["primary_device"]

            hour = np.random.randint(0, 24)
            if hour < 6:
                tod = "night"
            elif hour < 12:
                tod = "morning"
            elif hour < 18:
                tod = "afternoon"
            else:
                tod = "evening"

            rows.append({
                "recommendation_id": f"rec_{counter:06d}",
                "user_id": uid,
                "movie_id": np.random.choice(movies_df["movie_id"].values),
                "recommendation_date": rec_date,
                "recommendation_type": rec_type,
                "recommendation_score": score,
                "was_clicked": clicked,
                "position_in_list": position,
                "device_type": device,
                "time_of_day": tod,
                "algorithm_version": np.random.choice(["v1.2", "v1.3", "v1.4", "v2.0"]),
            })

    return pd.DataFrame(rows)


def generate_reviews(users_df, movies_df):
    print("  Generating reviews...")
    rows = []
    counter = 0

    for _, user in users_df.iterrows():
        n = int(user["_n_reviews"])

        for _ in range(n):
            counter += 1
            days_ago = np.random.randint(0, 365)
            review_date = (pd.Timestamp(SNAPSHOT) - timedelta(days=days_ago)).strftime("%Y-%m-%d")

            avg_r = user["_avg_rating"]
            neg_rate = user["_negative_rate"]

            r = np.random.random()
            if r < neg_rate * 0.5:
                rating = np.random.choice([1, 2])
                sentiment = "negative"
                sent_score = round(np.clip(np.random.normal(0.2, 0.1), 0.01, 0.4), 3)
                text = np.random.choice(REVIEW_TEXTS_NEGATIVE)
            elif r < neg_rate * 0.5 + 0.3:
                rating = 3
                sentiment = "neutral"
                sent_score = round(np.clip(np.random.normal(0.5, 0.1), 0.3, 0.7), 3)
                text = np.random.choice(REVIEW_TEXTS_NEUTRAL)
            else:
                rating = np.random.choice([4, 5])
                sentiment = "positive"
                sent_score = round(np.clip(np.random.normal(0.8, 0.1), 0.5, 1.0), 3)
                text = np.random.choice(REVIEW_TEXTS_POSITIVE)

            helpful = int(np.random.exponential(2))
            total = helpful + int(np.random.exponential(3))
            is_verified = np.random.random() < 0.85
            device = user["primary_device"]

            rows.append({
                "review_id": f"review_{counter:06d}",
                "user_id": user["user_id"],
                "movie_id": np.random.choice(movies_df["movie_id"].values),
                "rating": rating,
                "review_date": review_date,
                "device_type": device,
                "is_verified_watch": is_verified,
                "helpful_votes": float(helpful),
                "total_votes": float(total),
                "review_text": text,
                "sentiment": sentiment,
                "sentiment_score": sent_score,
            })

    return pd.DataFrame(rows)


def inject_artifacts(users_df, movies_df, watch_df, search_df, rec_df, reviews_df):
    print("  Injecting realistic artifacts (duplicates, outliers, missing values)...")

    dup_idx = np.random.choice(len(watch_df), size=int(len(watch_df) * 0.03), replace=False)
    watch_dups = watch_df.iloc[dup_idx].copy()
    watch_df = pd.concat([watch_df, watch_dups], ignore_index=True)

    dup_idx = np.random.choice(len(search_df), size=int(len(search_df) * 0.02), replace=False)
    search_dups = search_df.iloc[dup_idx].copy()
    search_df = pd.concat([search_df, search_dups], ignore_index=True)

    dup_idx = np.random.choice(len(rec_df), size=int(len(rec_df) * 0.025), replace=False)
    rec_dups = rec_df.iloc[dup_idx].copy()
    rec_df = pd.concat([rec_df, rec_dups], ignore_index=True)

    outlier_idx = np.random.choice(len(watch_df), size=int(len(watch_df) * 0.015), replace=False)
    watch_df.loc[outlier_idx, "watch_duration_minutes"] = watch_df.loc[outlier_idx, "watch_duration_minutes"] * np.random.uniform(5, 15, size=len(outlier_idx))

    missing_watch = np.random.choice(len(watch_df), size=int(len(watch_df) * 0.05), replace=False)
    watch_df.loc[missing_watch, "watch_duration_minutes"] = np.nan
    watch_df.loc[missing_watch, "progress_percentage"] = np.nan
    watch_df.loc[np.random.choice(len(watch_df), size=int(len(watch_df) * 0.08), replace=False), "user_rating"] = np.nan

    missing_search = np.random.choice(len(search_df), size=int(len(search_df) * 0.06), replace=False)
    search_df.loc[missing_search, "search_duration_seconds"] = np.nan

    missing_rec = np.random.choice(len(rec_df), size=int(len(rec_df) * 0.04), replace=False)
    rec_df.loc[missing_rec, "recommendation_score"] = np.nan

    missing_users_age = np.random.choice(len(users_df), size=int(len(users_df) * 0.05), replace=False)
    users_df.loc[missing_users_age, "age"] = np.nan

    missing_users_spend = np.random.choice(len(users_df), size=int(len(users_df) * 0.04), replace=False)
    users_df.loc[missing_users_spend, "monthly_spend"] = np.nan

    missing_users_household = np.random.choice(len(users_df), size=int(len(users_df) * 0.06), replace=False)
    users_df.loc[missing_users_household, "household_size"] = np.nan

    missing_users_gender = np.random.choice(len(users_df), size=int(len(users_df) * 0.03), replace=False)
    users_df.loc[missing_users_gender, "gender"] = None

    missing_reviews = np.random.choice(len(reviews_df), size=int(len(reviews_df) * 0.07), replace=False)
    reviews_df.loc[missing_reviews, "sentiment_score"] = np.nan
    reviews_df.loc[missing_reviews, "helpful_votes"] = np.nan
    reviews_df.loc[missing_reviews, "total_votes"] = np.nan

    n_artifact_users = int(len(users_df) * 0.02)
    artifact_users = np.random.choice(len(users_df), size=n_artifact_users, replace=False)
    users_df.loc[artifact_users, "monthly_spend"] = users_df.loc[artifact_users, "monthly_spend"].apply(
        lambda x: x * np.random.choice([50, 100, 200]) if pd.notna(x) and np.random.random() < 0.3 else x
    )

    future_dates_idx = np.random.choice(len(watch_df), size=int(len(watch_df) * 0.01), replace=False)
    watch_df.loc[future_dates_idx, "watch_date"] = "2026-03-15"

    reviews_df.loc[np.random.choice(len(reviews_df), size=int(len(reviews_df) * 0.01), replace=False), "review_text"] = np.nan

    rec_df.loc[np.random.choice(len(rec_df), size=int(len(rec_df) * 0.03), replace=False), "algorithm_version"] = None

    return users_df, movies_df, watch_df, search_df, rec_df, reviews_df


def save_clean(users_df, movies_df, watch_df, search_df, rec_df, reviews_df):
    print("  Saving CSVs...")

    users_out = users_df.drop(columns=[
        c for c in users_df.columns if c.startswith("_")
    ])
    users_out["is_active"] = users_out["is_active"].astype(bool)

    movies_df.to_csv(OUT / "movies.csv", index=False)
    users_out.to_csv(OUT / "users.csv", index=False)
    watch_df.to_csv(OUT / "watch_history.csv", index=False)
    search_df.to_csv(OUT / "search_logs.csv", index=False)
    rec_df.to_csv(OUT / "recommendation_logs.csv", index=False)
    reviews_df.to_csv(OUT / "reviews.csv", index=False)

    stats = {
        "n_users": len(users_df),
        "n_movies": len(movies_df),
        "n_watch": len(watch_df),
        "n_search": len(search_df),
        "n_rec": len(rec_df),
        "n_reviews": len(reviews_df),
        "churn_rate": float(users_df["churn"].mean()),
    }
    with open(OUT / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return stats


def main():
    print("=" * 60)
    print("SYNTHETIC DATASET GENERATOR — Realistic Churn Patterns")
    print("=" * 60)

    movies_df = generate_movies()
    users_df = generate_users_and_behavior(movies_df)
    watch_df = generate_watch_history(users_df, movies_df)
    search_df = generate_search_logs(users_df)
    rec_df = generate_recommendation_logs(users_df, movies_df)
    reviews_df = generate_reviews(users_df, movies_df)

    users_df, movies_df, watch_df, search_df, rec_df, reviews_df = inject_artifacts(
        users_df, movies_df, watch_df, search_df, rec_df, reviews_df
    )

    stats = save_clean(users_df, movies_df, watch_df, search_df, rec_df, reviews_df)

    print(f"\n  Users: {stats['n_users']}")
    print(f"  Churn rate: {stats['churn_rate']:.1%}")
    print(f"  Watch sessions: {stats['n_watch']}")
    print(f"  Searches: {stats['n_search']}")
    print(f"  Recommendations: {stats['n_rec']}")
    print(f"  Reviews: {stats['n_reviews']}")
    print(f"\n  Saved to {OUT}/")

    from scipy import stats as sp_stats
    print("\n  Feature correlations with churn:")
    plan_rank_map = {"Basic": 0, "Standard": 1, "Premium": 2, "Premium+": 3}
    corr_features = [
        ("plan_rank", users_df["subscription_plan"].map(plan_rank_map)),
        ("monthly_spend", users_df["monthly_spend"].fillna(0)),
        ("n_sessions", users_df["_n_sessions"]),
        ("completion_rate", users_df["_completion_rate"]),
        ("avg_progress", users_df["_avg_progress"]),
        ("early_drop_rate", users_df["_early_drop_rate"]),
        ("series_abandon_rate", users_df["_series_abandon_rate"]),
        ("tenure_days", (pd.Timestamp(SNAPSHOT) - pd.to_datetime(users_df["subscription_start_date"])).dt.days),
        ("avg_rating", users_df["_avg_rating"]),
        ("sessions_per_day", users_df["_sessions_per_day"]),
        ("declining_engagement", users_df["_engagement_trend"].apply(lambda x: float(x < -0.3))),
        ("no_click_rate", users_df["_no_click_rate"]),
        ("search_to_watch_ratio", users_df["_search_to_watch_ratio"]),
        ("rec_ctr", users_df["_rec_ctr"]),
        ("rec_ignore_streak", users_df["_rec_ignore_streak"]),
        ("binge_ratio", users_df["_binge_ratio"]),
        ("weekend_engagement_ratio", users_df["_weekend_engagement_ratio"]),
        ("genre_hop_rate", users_df["_genre_hop_rate"]),
        ("negative_rate", users_df["_negative_rate"]),
    ]

    for name, vals in corr_features:
        r, p = sp_stats.pointbiserialr(users_df["churn"], vals)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"    {name:25s}: r={r:+.4f}  p={p:.6f}  {sig}")

    print("\nDone!")


if __name__ == "__main__":
    main()
