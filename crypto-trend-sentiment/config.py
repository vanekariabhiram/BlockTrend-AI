
import os
from dotenv import load_dotenv
load_dotenv()

class Settings:
    COINGECKO_BASE = "https://api.coingecko.com/api/v3"
    NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
    ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "artifacts")
    MODEL_PATH = os.path.join(ARTIFACT_DIR, "lstm_model.keras")
    SCALER_PATH = os.path.join(ARTIFACT_DIR, "scaler.pkl")
    FEATURE_PATH = os.path.join(ARTIFACT_DIR, "features.csv")
    SENTI_MODEL = os.getenv("SENTI_MODEL", "ProsusAI/finbert")
    DEFAULT_WINDOW = int(os.getenv("WINDOW", "30"))
    DEFAULT_EPOCHS = int(os.getenv("EPOCHS", "8"))
    DEFAULT_SYMBOL = os.getenv("SYMBOL", "bitcoin")

settings = Settings()
