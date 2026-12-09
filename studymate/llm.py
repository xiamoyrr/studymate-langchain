"""Model factory for online APIs, local Ollama, and offline demo mode."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from .config import Settings

_MOCK_RESPONSES = [
    "这是 StudyMate 的演示回复：当前没有连接真实大模型。"
    "请在侧边栏选择 OpenAI、DeepSeek、通义千问或 Ollama，并填写 API Key / Base URL。",
    "演示模式只用于检查界面和流程。配置真实模型后，我会结合知识库内容回答问题。",
]


def build_llm(settings: Settings) -> BaseChatModel:
    """Create a chat model from the resolved settings.

    ``openai`` also covers any OpenAI-compatible endpoint (DeepSeek, Qwen,
    SiliconFlow, vLLM, etc.); the provider-specific defaults only fill in the
    usual base URL and environment variable name.
    """

    if settings.provider == "mock":
        return FakeListChatModel(responses=_MOCK_RESPONSES)

    if settings.provider != "ollama" and not settings.api_key:
        env_hint = {
            "openai": "OPENAI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "qwen": "DASHSCOPE_API_KEY",
            "siliconflow": "SILICONFLOW_API_KEY",
        }.get(settings.provider, "LLM_API_KEY")
        raise ValueError(
            f"缺少 {settings.provider} 的 API Key。请填写侧边栏的 API Key，"
            f"或在 .env 中设置 {env_hint}。"
        )

    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key or "ollama",
        base_url=settings.base_url,
        temperature=settings.temperature,
        timeout=60,
        max_retries=2,
    )


def test_connection(settings: Settings) -> str:
    """Send a tiny prompt and return the model's reply."""

    if settings.provider == "mock":
        return "演示模式：未连接真实模型。"

    llm = build_llm(settings)
    response = llm.invoke([HumanMessage(content="请只回复：连接成功")])
    content = response.content
    if isinstance(content, list):
        return " ".join(str(part) for part in content)
    return str(content)
