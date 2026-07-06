from app.config import BACKEND_DIR, PROJECT_ROOT, Settings


def test_settings_prefers_project_root_env_file() -> None:
    settings = Settings()

    assert (PROJECT_ROOT / ".env").exists()
    assert (BACKEND_DIR / ".env").exists()
    assert settings.ollama_host == "http://localhost:11434"
    assert settings.ocr_vision_model == "qwen2.5vl:7b"
    assert settings.ollama_model == "qwen2.5vl:7b"
