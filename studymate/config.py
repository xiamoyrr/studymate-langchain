"""Configuration helpers for the StudyMate app.

All model settings can come from environment variables, so the app can be
started with an online API, a local Ollama server, or the offline demo mode.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

PROVIDER_LABELS = {
    "openai": "OpenAI / 任意 OpenAI 兼容接口",
    "deepseek": "DeepSeek",
    "qwen": "通义千问（DashScope 兼容模式）",
    "siliconflow": "SiliconFlow",
    "ollama": "本地 Ollama（离线）",
    "mock": "演示模式（不调用模型）",
}

PROVIDER_DEFAULTS: dict[str, dict[str, str | None]] = {
    "openai": {
        "base_url": None,
        "model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "key_env": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "key_env": "DASHSCOPE_API_KEY",
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "key_env": "SILICONFLOW_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
        "key_env": None,
    },
    "mock": {
        "base_url": None,
        "model": "demo",
        "key_env": None,
    },
}


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for one model provider."""

    provider: str
    model: str
    api_key: str | None
    base_url: str | None
    temperature: float = 0.3


def default_model(provider: str) -> str:
    return str(PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])["model"])


def default_base_url(provider: str) -> str:
    value = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])["base_url"]
    return value or ""


def provider_key_env(provider: str) -> str | None:
    value = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])["key_env"]
    return str(value) if value else None


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_settings(
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float | None = None,
) -> Settings:
    """Resolve settings with explicit UI values taking precedence over env vars."""

    resolved_provider = (provider or os.getenv("LLM_PROVIDER") or "openai").lower()
    if resolved_provider not in PROVIDER_DEFAULTS:
        resolved_provider = "openai"

    defaults = PROVIDER_DEFAULTS[resolved_provider]
    resolved_model = model or os.getenv("LLM_MODEL") or str(defaults["model"])

    explicit_key = (api_key or "").strip()
    env_key = os.getenv("LLM_API_KEY", "").strip()
    provider_key_env_name = provider_key_env(resolved_provider)
    provider_key = os.getenv(provider_key_env_name, "").strip() if provider_key_env_name else ""

    if resolved_provider == "ollama":
        resolved_key = "ollama"
    elif resolved_provider == "mock":
        resolved_key = "demo"
    else:
        resolved_key = explicit_key or env_key or provider_key or None

    resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or defaults["base_url"]
    if resolved_base_url is not None:
        resolved_base_url = str(resolved_base_url).strip() or None

    resolved_temperature = (
        temperature
        if temperature is not None
        else _env_float("LLM_TEMPERATURE", 0.3)
    )

    return Settings(
        provider=resolved_provider,
        model=resolved_model,
        api_key=resolved_key,
        base_url=resolved_base_url,
        temperature=resolved_temperature,
    )
