from pathlib import Path

from studymate.documents import load_paths, split_documents
from studymate.retriever import build_retriever

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def build_sample_retriever():
    documents = load_paths(sorted(SAMPLE_DIR.glob("*.md")))
    assert documents, "sample documents should not be empty"
    chunks = split_documents(documents, chunk_size=400, chunk_overlap=60)
    return build_retriever(chunks, k=4)


def test_retriever_finds_rag_content():
    retriever = build_sample_retriever()
    docs = retriever.invoke("什么是 RAG？")
    assert docs
    assert any("RAG" in doc.page_content or "检索增强" in doc.page_content for doc in docs)


def test_retriever_finds_feynman_content():
    retriever = build_sample_retriever()
    docs = retriever.invoke("如何用费曼技巧学习 LangChain？")
    assert docs
    assert any("费曼" in doc.page_content for doc in docs)


def test_retriever_returns_empty_for_blank_query():
    retriever = build_sample_retriever()
    assert retriever.invoke("   ") == []
