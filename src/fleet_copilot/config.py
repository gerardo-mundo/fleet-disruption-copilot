"""Application configuration and environment validation."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str
    checkpoint_database_url: str | None = None
    llm_model: str = "gemini-3.5-flash-lite"
    environment: str = "development"
    osrm_base_url: str = "http://router.project-osrm.org"
    open_meteo_base_url: str = "https://api.open-meteo.com/v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Get application settings."""
    return Settings()