from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SUPERSET_DIR = BASE_DIR / "generated" / "superset"
SUPERSET_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = str(SUPERSET_DIR / "superset_home")

SECRET_KEY = "gXol1MlmWPb1I8z8g0DNl53ngpcHqnAem87wEu2H6aSq6ajBKkxLaIds"

SQLALCHEMY_DATABASE_URI = f"sqlite:///{SUPERSET_DIR / 'superset_metadata.db'}"

WTF_CSRF_ENABLED = False
TALISMAN_ENABLED = False
PREVENT_UNSAFE_DB_CONNECTIONS = False
ENABLE_PROXY_FIX = True

SQLALCHEMY_TRACK_MODIFICATIONS = False
