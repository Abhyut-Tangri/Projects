import os

from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]
DB_PATH = os.environ.get("DB_PATH", "data/app.db")
GOOGLE_CALENDAR_ID = os.environ["GOOGLE_CALENDAR_ID"]
TIMEZONE = os.environ.get("TIMEZONE", "America/Chicago")
FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")

CLIENT_SECRETS_PATH = os.environ.get("GOOGLE_CLIENT_SECRETS_PATH", "credentials/client_secret.json")
TOKEN_PATH = os.environ.get("GOOGLE_TOKEN_PATH", "credentials/token.json")
