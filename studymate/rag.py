"""RAG and general chat chains built with LangChain LCEL."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.language_models.chat_models import BaseChatModel

from .retriever import TfidfRetriever

RAG_SYSTEM_PROMPT = """你是 StudyMate，一名严谨、耐心的学习助手。
请优先依据“参考资料”回答问题，并在关键结论后标注引用编号，例如 [1]。
如果参考资料不足以回答，请明确说明“资料中没有提到”，再给出一般性建议。
回答使用简体中文，结构清晰；不要编造资料中不存在的引用。"""

CHAT_SYSTEM_PROMPT = """你是 StudyMate，一名面向大学生的学习助手。
请用简体中文、结构清晰地回答；涉及事实时说明依据，不确定时直接说明。"""


def format_docs(documents: list[Document]) -> str:
    if not documents:
        return "（没有检索到参考资料）"
    blocks = []
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "未知来源")
        blocks.append(f"[{index}] 来源：{source}\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def build_rag_chain(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            (
                "human",
                "参考资料：\n{context}\n\n"
                "请基于上述资料回答问题。\n问题：{question}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_chat_chain(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CHAT_SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def answer_with_sources(
    chain: Any,
    retriever: TfidfRetriever | None,
    question: str,
    history: list[BaseMessage] | None = None,
) -> tuple[str, list[Document]]:
    documents = retriever.invoke(question) if retriever is not None else []
    context = format_docs(documents)
    answer = chain.invoke(
        {
            "context": context,
            "question": question,
            "history": history or [],
        }
    )
    return answer, documents


def to_history(messages: list[dict[str, Any]], limit: int = 8) -> list[BaseMessage]:
    """Convert the UI message list into LangChain chat messages."""

    history: list[BaseMessage] = []
    for message in messages[-limit:]:
        role = message.get("role")
        content = str(message.get("content", ""))
        if not content:
            continue
        if role == "user":
            history.append(HumanMessage(content=content))
        elif role == "assistant":
            history.append(AIMessage(content=content))
    return history


def sources_from_documents(
    documents: list[Document], snippet_length: int = 420
) -> list[dict[str, str]]:
    sources = []
    for doc in documents:
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > snippet_length:
            snippet = snippet[:snippet_length].rstrip() + "…"
        sources.append(
            {
                "source": str(doc.metadata.get("source", "未知来源")),
                "snippet": snippet,
            }
        )
    return sources
