"""A lightweight, offline TF-IDF retriever.

The project intentionally avoids a vector database and embedding API so that
the demo can run with no GPU, no network, and no extra service.  The retriever
still implements LangChain's ``BaseRetriever`` contract and can be swapped for
a FAISS/Chroma retriever later without changing the chain code.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-鿿]")


def tokenize(text: str) -> list[str]:
    """Tokenize English words and Chinese characters, plus adjacent bigrams.

    The bigrams make short Chinese phrases such as “检索增强” easier to match
    without adding a segmentation dependency such as jieba.
    """

    tokens = _TOKEN_RE.findall(text.lower())
    bigrams = [f"{left} {right}" for left, right in zip(tokens, tokens[1:])]
    return tokens + bigrams


class TfidfRetriever(BaseRetriever):
    """Retrieve the most similar chunks with TF-IDF cosine similarity."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document]
    idf: dict[str, float]
    document_vectors: list[dict[str, float]]
    document_norms: list[float]
    k: int = 4

    @classmethod
    def from_documents(cls, documents: list[Document], k: int = 4) -> "TfidfRetriever":
        if not documents:
            raise ValueError("知识库为空，无法构建检索器")

        tokenized = [tokenize(doc.page_content) for doc in documents]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized:
            document_frequency.update(set(tokens))

        total_documents = len(tokenized)
        idf = {
            term: math.log((1 + total_documents) / (1 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }

        document_vectors: list[dict[str, float]] = []
        document_norms: list[float] = []
        for tokens in tokenized:
            if not tokens:
                document_vectors.append({})
                document_norms.append(1.0)
                continue
            term_frequency = Counter(tokens)
            vector = {
                term: (count / len(tokens)) * idf[term]
                for term, count in term_frequency.items()
            }
            norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
            document_vectors.append(vector)
            document_norms.append(norm)

        return cls(
            documents=documents,
            idf=idf,
            document_vectors=document_vectors,
            document_norms=document_norms,
            k=k,
        )

    def _query_vector(self, query: str) -> tuple[dict[str, float], float]:
        tokens = tokenize(query)
        if not tokens:
            return {}, 1.0
        term_frequency = Counter(tokens)
        vector = {
            term: (count / len(tokens)) * self.idf[term]
            for term, count in term_frequency.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
        return vector, norm

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        if not query.strip():
            return []

        query_vector, query_norm = self._query_vector(query)
        if not query_vector:
            return []

        scored: list[tuple[float, int]] = []
        for index, document_vector in enumerate(self.document_vectors):
            if not document_vector:
                continue
            dot = sum(
                value * document_vector.get(term, 0.0)
                for term, value in query_vector.items()
            )
            if dot <= 0:
                continue
            score = dot / (query_norm * self.document_norms[index])
            scored.append((score, index))

        scored.sort(reverse=True)
        return [self.documents[index] for _, index in scored[: self.k]]


def build_retriever(documents: list[Document], k: int = 4) -> TfidfRetriever:
    return TfidfRetriever.from_documents(documents, k=k)
