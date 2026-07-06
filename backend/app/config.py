from pathlib import Path
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AI Grading Platform"
    database_url: str = "postgresql+asyncpg://grader:grader@localhost:5432/ai_grading"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    upload_dir: Path = Path("uploads")
    processed_dir: Path = Path("processed")
    report_dir: Path = Path("reports")

    llm_provider: str = "ollama"
    ollama_host: str = "http://192.168.1.82:11436"
    ollama_model: str = "qwen2.5:3b"
    ocr_vision_provider: str = "ollama"
    ocr_vision_model: str = "ydeepak2310/sarvam-30b-IQ2_M:latest"
    ocr_vision_timeout_seconds: int = 300
    ocr_vision_enabled: bool = True
    ocr_vision_num_ctx: int = 16384
    ocr_vision_num_predict: int = 1536
    ocr_debug_allow_thinking_fallback: bool = False
    ocr_debug_save_stage1: bool = False
    llm_timeout_seconds: int = 300
    answer_mapping_timeout_seconds: int = 180
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"

    ocr_confidence_threshold: float = 0.75
    ocr_language: str = "en"
    assessment_ocr_dpi: int = 300
    submission_ocr_dpi: int = 320
    submission_ocr_max_pages: int = 20
    answer_mapping_batch_size: int = 5
    answer_mapping_page_char_limit: int = 2500
    max_upload_mb: int = 50
    run_migrations_on_startup: bool = False

    @field_validator("database_url")
    @classmethod
    def use_async_postgres_driver(cls, value: str) -> str:
        if value.startswith("postgresql+psycopg2://"):
            return value.replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1)
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.report_dir.mkdir(parents=True, exist_ok=True)
    return settings
