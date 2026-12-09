"""StudyMate Streamlit entry point."""

from __future__ import annotations

import json
import os

import streamlit as st

from studymate.chains import build_plan_chain, demo_plan, parse_plan, plan_to_markdown
from studymate.config import (
    PROVIDER_LABELS,
    default_base_url,
    default_model,
    load_settings,
)
from studymate.documents import (
    load_documents,
    load_sample_documents,
    split_documents,
)
from studymate.llm import build_llm, test_connection
from studymate.rag import (
    answer_with_sources,
    build_chat_chain,
    build_rag_chain,
    sources_from_documents,
    to_history,
)
from studymate.retriever import build_retriever

st.set_page_config(
    page_title="StudyMate · LangChain 学习助手",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1100px; padding-top: 1.4rem;}
    [data-testid="stSidebar"] {background: #f7f9fc;}
    .hero-sub {color: #5b6472; font-size: 0.95rem; margin-top: -0.4rem;}
    .source-box {background: #f8fafc; border-left: 3px solid #7c9cbf;
                 padding: 0.6rem 0.8rem; margin: 0.4rem 0; border-radius: 4px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults = {
        "messages": [],
        "retriever": None,
        "chunks": [],
        "indexed_files": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def rebuild_index(files: list[tuple[str, bytes]], source_label: str) -> None:
    try:
        documents = load_documents(files)
        if not documents:
            st.warning("没有读到有效内容，请检查文件是否为空。")
            return
        chunks = split_documents(documents)
        if not chunks:
            st.warning("文档内容过短，无法切分。")
            return
        retriever = build_retriever(chunks, k=4)
        st.session_state.retriever = retriever
        st.session_state.chunks = chunks
        st.session_state.indexed_files = sorted(
            {str(doc.metadata.get("source", source_label)) for doc in documents}
        )
        st.success(f"知识库已更新：{len(documents)} 个文件，{len(chunks)} 个片段。")
    except Exception as exc:  # pragma: no cover - UI error path
        st.error(f"构建知识库失败：{exc}")


init_state()

if (
    os.getenv("STUDYMATE_AUTOLOAD_SAMPLES", "").lower() in {"1", "true", "yes"}
    and st.session_state.retriever is None
):
    samples = load_sample_documents()
    if samples:
        sample_chunks = split_documents(samples)
        st.session_state.retriever = build_retriever(sample_chunks, k=4)
        st.session_state.chunks = sample_chunks
        st.session_state.indexed_files = sorted(
            {str(doc.metadata.get("source", "示例资料")) for doc in samples}
        )

# ---------------------------------------------------------------------------
# Sidebar: model settings and knowledge base
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 模型设置")
    initial_settings = load_settings()
    provider_options = list(PROVIDER_LABELS)
    default_index = (
        provider_options.index(initial_settings.provider)
        if initial_settings.provider in provider_options
        else 0
    )
    provider = st.selectbox(
        "模型提供方",
        options=provider_options,
        format_func=lambda value: PROVIDER_LABELS[value],
        index=default_index,
    )
    model_default = (
        initial_settings.model
        if provider == initial_settings.provider
        else default_model(provider)
    )
    base_url_default = (
        (initial_settings.base_url or "")
        if provider == initial_settings.provider
        else default_base_url(provider)
    )
    model = st.text_input(
        "模型名称",
        value=model_default,
        key=f"model_{provider}",
        help="使用提供方的模型 ID，例如 deepseek-chat、qwen-plus、qwen2.5:7b。",
    )
    base_url = st.text_input(
        "Base URL（可选）",
        value=base_url_default,
        key=f"base_{provider}",
        help="OpenAI 兼容接口地址。Ollama 默认 http://localhost:11434/v1。",
    )
    api_key = st.text_input(
        "API Key（可选）",
        type="password",
        key=f"key_{provider}",
        placeholder="留空则读取 .env 中的配置",
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)

    settings = load_settings(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )

    if provider not in {"mock", "ollama"} and not settings.api_key:
        st.warning(
            "未检测到 API Key。请填写 Key，或在 .env 中配置；"
            "也可以切换到“演示模式”先检查界面。"
        )

    if st.button("测试连接", use_container_width=True):
        with st.spinner("正在连接模型…"):
            try:
                reply = test_connection(settings)
                st.success(f"连接成功：{reply[:120]}")
            except Exception as exc:
                st.error(f"连接失败：{exc}")

    st.divider()
    st.header("📄 知识库")
    uploads = st.file_uploader(
        "上传资料（txt / md / pdf）",
        type=["txt", "md", "markdown", "pdf"],
        accept_multiple_files=True,
    )

    col_build, col_sample = st.columns(2)
    if col_build.button("构建知识库", use_container_width=True):
        if not uploads:
            st.warning("请先选择文件。")
        else:
            rebuild_index([(item.name, item.getvalue()) for item in uploads], "上传文件")

    if col_sample.button("加载示例", use_container_width=True):
        samples = load_sample_documents()
        if not samples:
            st.warning("示例目录为空。")
        else:
            rebuild_index(
                [(doc.metadata["source"], doc.page_content.encode("utf-8")) for doc in samples],
                "示例资料",
            )

    if st.session_state.retriever is not None:
        st.caption(
            f"已索引 {len(st.session_state.indexed_files)} 个文件、"
            f"{len(st.session_state.chunks)} 个片段。"
        )
        if st.button("清空知识库", use_container_width=True):
            st.session_state.retriever = None
            st.session_state.chunks = []
            st.session_state.indexed_files = []
            st.rerun()
    else:
        st.caption("尚未构建知识库。可以先点“加载示例”。")

    st.divider()
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("📚 StudyMate")
st.markdown(
    '<p class="hero-sub">基于 LangChain 的本地知识库学习助手：RAG 问答 + 结构化学习计划。</p>',
    unsafe_allow_html=True,
)

if provider == "mock":
    st.info(
        "当前是演示模式：不会调用真实大模型，适合检查界面和流程。"
        "在侧边栏切换到 OpenAI / DeepSeek / 通义千问，或连接本地 Ollama，即可获得真实回答。"
    )

mode = st.radio(
    "选择功能",
    ["💬 知识库问答", "🗓️ 学习计划"],
    horizontal=True,
    label_visibility="collapsed",
)

if mode == "💬 知识库问答":
    if not st.session_state.messages:
        st.caption(
            "先在上传区加载资料，或点击“加载示例”；然后在下方提问。"
            "例如：什么是 RAG？/ 如何用费曼技巧学习 LangChain？"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources") or []
            if sources:
                with st.expander(f"查看引用来源（{len(sources)} 条）"):
                    for index, source in enumerate(sources, start=1):
                        st.markdown(
                            f'<div class="source-box"><strong>[{index}] '
                            f'{source["source"]}</strong><br>{source["snippet"]}</div>',
                            unsafe_allow_html=True,
                        )

    question = st.chat_input("基于知识库提问，或直接和模型对话…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        history = to_history(st.session_state.messages[:-1])
        with st.chat_message("assistant"):
            with st.spinner("正在思考…"):
                try:
                    llm = build_llm(settings)
                    if st.session_state.retriever is not None:
                        chain = build_rag_chain(llm)
                        answer, documents = answer_with_sources(
                            chain, st.session_state.retriever, question, history
                        )
                        sources = sources_from_documents(documents)
                    else:
                        chain = build_chat_chain(llm)
                        answer = chain.invoke(
                            {"question": question, "history": history}
                        )
                        sources = []

                    st.markdown(answer)
                    if sources:
                        with st.expander(f"查看引用来源（{len(sources)} 条）"):
                            for index, source in enumerate(sources, start=1):
                                st.markdown(
                                    f'<div class="source-box"><strong>[{index}] '
                                    f'{source["source"]}</strong><br>{source["snippet"]}</div>',
                                    unsafe_allow_html=True,
                                )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as exc:
                    st.error(f"调用失败：{exc}")

else:
    st.subheader("生成一份可执行的学习计划")
    col_topic, col_level = st.columns([2, 1])
    with col_topic:
        topic = st.text_input("学习主题", "LangChain 与 RAG")
    with col_level:
        level = st.selectbox(
            "当前基础",
            ["零基础", "有一些编程基础", "熟悉 Python", "有 LangChain 经验"],
        )

    col_days, col_hours = st.columns(2)
    with col_days:
        days = st.slider("计划天数", 3, 30, 7)
    with col_hours:
        hours = st.slider("每天可用时间（小时）", 1.0, 8.0, 2.0, 0.5)

    if st.button("生成学习计划", type="primary"):
        raw_output = None
        try:
            with st.spinner("正在生成计划…"):
                if provider == "mock":
                    plan = demo_plan(topic, days, hours, level)
                else:
                    llm = build_llm(settings)
                    chain = build_plan_chain(llm)
                    raw_output = chain.invoke(
                        {
                            "topic": topic,
                            "days": days,
                            "hours": hours,
                            "level": level,
                        }
                    )
                    plan = parse_plan(raw_output)

            st.markdown(plan_to_markdown(plan))
            st.download_button(
                "下载计划 JSON",
                data=json.dumps(plan.model_dump(), ensure_ascii=False, indent=2),
                file_name="study_plan.json",
                mime="application/json",
            )
            if raw_output:
                with st.expander("查看模型原始输出"):
                    st.code(raw_output, language="json")
        except Exception as exc:
            st.error(f"生成失败：{exc}")
            if raw_output:
                with st.expander("查看模型原始输出"):
                    st.code(raw_output, language="json")

st.divider()
st.caption(
    "StudyMate · LangChain + Streamlit · 仅供课程学习使用。"
    "回答由模型生成，请对关键结论自行核对。"
)
