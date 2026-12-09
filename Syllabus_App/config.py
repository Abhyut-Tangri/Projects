import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
DB_PATH = os.environ.get("DB_PATH", "data/app.db")
GOOGLE_CALENDAR_ID = os.environ["GOOGLE_CALENDAR_ID"]
TIMEZONE = os.environ.get("TIMEZONE", "America/Chicago")
FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")

CLIENT_SECRETS_PATH = os.environ.get("GOOGLE_CLIENT_SECRETS_PATH", "credentials/client_secret.json")
TOKEN_PATH = os.environ.get("GOOGLE_TOKEN_PATH", "credentials/token.json")

CANVAS_BASE_URL = os.environ.get("CANVAS_BASE_URL")
CANVAS_ACCESS_TOKEN = os.environ.get("CANVAS_ACCESS_TOKEN")
