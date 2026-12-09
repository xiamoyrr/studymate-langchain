from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from studymate.documents import load_paths, split_documents
from studymate.rag import (
    answer_with_sources,
    build_chat_chain,
    build_rag_chain,
    sources_from_documents,
    to_history,
)
from studymate.retriever import build_retriever

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def sample_retriever():
    docs = load_paths(sorted(SAMPLE_DIR.glob("*.md")))
    chunks = split_documents(docs, chunk_size=400, chunk_overlap=60)
    return build_retriever(chunks, k=3)


def test_rag_chain_returns_answer_and_sources():
    retriever = sample_retriever()
    llm = FakeListChatModel(responses=["RAG 是检索增强生成，会先检索资料再回答。[1]"])
    chain = build_rag_chain(llm)

    answer, documents = answer_with_sources(chain, retriever, "什么是 RAG？", [])

    assert "检索增强" in answer
    assert documents
    sources = sources_from_documents(documents)
    assert sources
    assert {"source", "snippet"} <= set(sources[0])


def test_chat_chain_without_retriever():
    llm = FakeListChatModel(responses=["你好，我是 StudyMate。"])
    chain = build_chat_chain(llm)
    answer = chain.invoke({"question": "你好", "history": []})
    assert answer == "你好，我是 StudyMate。"


def test_history_conversion_keeps_recent_turns():
    messages = [
        {"role": "user", "content": f"问题 {index}"} if index % 2 == 0
        else {"role": "assistant", "content": f"回答 {index}"}
        for index in range(12)
    ]
    history = to_history(messages, limit=4)
    assert len(history) == 4
    assert isinstance(history[0], HumanMessage)
    assert isinstance(history[1], AIMessage)
