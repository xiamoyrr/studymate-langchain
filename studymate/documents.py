"""Document loading and chunking utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page)


def load_documents(files: Iterable[tuple[str, bytes]]) -> list[Document]:
    """Load uploaded ``(filename, content)`` pairs into LangChain documents."""

    documents: list[Document] = []
    for name, data in files:
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"不支持的文件类型：{name}")
        text = _read_pdf(data) if suffix == ".pdf" else _decode_bytes(data)
        text = text.strip()
        if text:
            documents.append(
                Document(page_content=text, metadata={"source": name})
            )
    return documents


def load_paths(paths: Iterable[str | Path]) -> list[Document]:
    """Load local text/markdown/pdf files from disk (used by tests and samples)."""

    documents: list[Document] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        data = path.read_bytes()
        text = _read_pdf(data) if path.suffix.lower() == ".pdf" else _decode_bytes(data)
        text = text.strip()
        if text:
            documents.append(
                Document(page_content=text, metadata={"source": path.name})
            )
    return documents


def load_sample_documents(sample_dir: str | Path | None = None) -> list[Document]:
    if sample_dir is None:
        sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample"
    directory = Path(sample_dir)
    if not directory.is_dir():
        return []
    paths = sorted(
        path for path in directory.iterdir() if path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    return load_paths(paths)


def split_documents(
    documents: list[Document],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split documents into overlapping chunks suitable for retrieval."""

    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    return [chunk for chunk in chunks if chunk.page_content.strip()]
