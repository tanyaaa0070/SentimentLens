"""
SentimentLens - Centralized Configuration
==========================================
Loads environment variables and provides typed settings for all modules.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env from project root ──────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


# ── Database Settings ────────────────────────────────────────────────
class DatabaseSettings:
    HOST: str = os.getenv("DB_HOST", "localhost")
    PORT: int = int(os.getenv("DB_PORT", "5432"))
    NAME: str = os.getenv("DB_NAME", "sentimentlens")
    USER: str = os.getenv("DB_USER", "postgres")
    PASSWORD: str = os.getenv("DB_PASSWORD", "your_password_here")

    @property
    def url(self) -> str:
        return (
            f"postgresql://{self.USER}:{self.PASSWORD}"
            f"@{self.HOST}:{self.PORT}/{self.NAME}"
        )

    @property
    def async_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.USER}:{self.PASSWORD}"
            f"@{self.HOST}:{self.PORT}/{self.NAME}"
        )


# ── API Settings ─────────────────────────────────────────────────────
class APISettings:
    HOST: str = os.getenv("API_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("API_PORT", "8000"))
    BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000")


# ── Model Settings ───────────────────────────────────────────────────
class ModelSettings:
    MODEL_NAME: str = "bert-base-uncased"
    MODEL_PATH: str = os.getenv("MODEL_PATH", str(ROOT_DIR / "model" / "saved_model"))
    TOKENIZER_PATH: str = os.getenv("TOKENIZER_PATH", str(ROOT_DIR / "model" / "saved_tokenizer"))
    MAX_SEQ_LENGTH: int = int(os.getenv("MAX_SEQ_LENGTH", "128"))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "32"))
    NUM_LABELS: int = 3  # Positive, Negative, Neutral
    LABEL_MAP: dict = {0: "Negative", 1: "Neutral", 2: "Positive"}
    REVERSE_LABEL_MAP: dict = {"Negative": 0, "Neutral": 1, "Positive": 2}
    LEARNING_RATE: float = 2e-5
    EPOCHS: int = 3
    WARMUP_STEPS: int = 500
    WEIGHT_DECAY: float = 0.01


# ── Streamlit Settings ───────────────────────────────────────────────
class StreamlitSettings:
    PORT: int = int(os.getenv("STREAMLIT_PORT", "8501"))
    API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000")


# ── Instantiate ──────────────────────────────────────────────────────
db_settings = DatabaseSettings()
api_settings = APISettings()
model_settings = ModelSettings()
streamlit_settings = StreamlitSettings()
