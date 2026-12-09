from studymate.config import load_settings


def test_ollama_needs_no_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    settings = load_settings(provider="ollama")
    assert settings.provider == "ollama"
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.api_key == "ollama"


def test_explicit_values_override_defaults():
    settings = load_settings(
        provider="deepseek",
        model="deepseek-chat",
        api_key="test-key",
        base_url="https://example.com/v1",
        temperature=0.1,
    )
    assert settings.provider == "deepseek"
    assert settings.model == "deepseek-chat"
    assert settings.api_key == "test-key"
    assert settings.base_url == "https://example.com/v1"
    assert settings.temperature == 0.1


def test_mock_provider_is_offline():
    settings = load_settings(provider="mock")
    assert settings.api_key == "demo"
    assert settings.base_url is None
