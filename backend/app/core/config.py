from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent  # backend/app
ARTIFACTS_DIR = BASE_DIR / "ml_artifacts"
DATA_DIR = BASE_DIR / "data"


class Settings(BaseSettings):
    app_name: str = "GridWise AI"
    environment: str = "development"
    database_url: str = "sqlite:///./gridwise.db"
    cors_origins: list[str] = ["http://localhost:5173"]
    anthropic_api_key: str | None = None  # optional: assistant is off if empty

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()