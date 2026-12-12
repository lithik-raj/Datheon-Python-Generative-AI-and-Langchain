"""LangChain-compatible document loaders, RecursiveCharacterTextSplitter, Embeddings, and FAISS Vector Store."""

from __future__ import annotations

import json
import os
import re
import tempfile
import zlib
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import faiss
import httpx
import numpy as np
from docx import Document as DocxDocument
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from pypdf import PdfReader

try:
    from sklearn.feature_extraction.text import HashingVectorizer
except ImportError:
    HashingVectorizer = None  # type: ignore[assignment]


def load_documents_from_bytes(filename: str, content: bytes) -> list[Document]:
    """Load PDF, DOCX, or text/markdown bytes into LangChain Documents with page metadata."""
    suffix = Path(filename).suffix.lower()
    docs: list[Document] = []

    if suffix == ".pdf":
        reader = PdfReader(BytesIO(content))
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_idx,
                            "total_pages": len(reader.pages),
                            "file_type": "pdf",
                        },
                    )
                )
        if not docs:
            raise ValueError(f"PDF '{filename}' has no extractable text.")
        return docs

    if suffix == ".docx":
        docx = DocxDocument(BytesIO(content))
        paragraphs = [p.text.strip() for p in docx.paragraphs if p.text and p.text.strip()]
        full_text = "\n\n".join(paragraphs).strip()
        if not full_text:
            raise ValueError(f"DOCX '{filename}' is empty.")
        return [
            Document(
                page_content=full_text,
                metadata={"source": filename, "page": 1, "total_pages": 1, "file_type": "docx"},
            )
        ]

    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"File '{filename}' is empty.")
    return [
        Document(
            page_content=text,
            metadata={"source": filename, "page": 1, "total_pages": 1, "file_type": suffix.lstrip(".") or "txt"},
        )
    ]


def load_documents_from_path(file_path: str | Path) -> list[Document]:
    """Load a local PDF, DOCX, TXT, or MD file into LangChain Documents."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    return load_documents_from_bytes(path.name, path.read_bytes())


class RecursiveCharacterTextSplitter:
    """Recursive text splitter preserving LangChain Document metadata across chunks."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: Optional[list[str]] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_text_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            splits = list(text)
        else:
            splits = text.split(sep)

        good_splits: list[str] = []
        current_parts: list[str] = []
        current_len = 0
        sep_len = len(sep)

        for piece in splits:
            piece_len = len(piece)
            added_len = piece_len + (sep_len if current_parts else 0)
            if current_len + added_len <= self.chunk_size:
                current_parts.append(piece)
                current_len += added_len
            else:
                if current_parts:
                    merged = sep.join(current_parts).strip()
                    if merged:
                        good_splits.append(merged)
                    # Build overlap tail from current_parts
                    overlap_parts: list[str] = []
                    overlap_len = 0
                    for prev in reversed(current_parts):
                        if overlap_len + len(prev) + (sep_len if overlap_parts else 0) <= self.chunk_overlap:
                            overlap_parts.insert(0, prev)
                            overlap_len += len(prev) + (sep_len if len(overlap_parts) > 1 else 0)
                        else:
                            break
                    current_parts = overlap_parts
                    current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1) * sep_len
                else:
                    current_parts = []
                    current_len = 0

                if piece_len > self.chunk_size and remaining_seps:
                    good_splits.extend(self._split_text_recursive(piece, remaining_seps))
                else:
                    current_parts.append(piece)
                    current_len += piece_len + (sep_len if len(current_parts) > 1 else 0)

        if current_parts:
            merged = sep.join(current_parts).strip()
            if merged:
                good_splits.append(merged)

        return good_splits

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split Documents recursively and attach chunk_index / chunk_id metadata."""
        chunks: list[Document] = []
        global_idx = 0
        for doc in documents:
            parts = self._split_text_recursive(doc.page_content, self.separators)
            for local_idx, part in enumerate(parts, start=1):
                global_idx += 1
                meta = dict(doc.metadata)
                meta["chunk_index"] = local_idx
                meta["chunk_id"] = f"{meta.get('source', 'doc')}#p{meta.get('page', 1)}-c{local_idx}"
                chunks.append(Document(page_content=part, metadata=meta))
        return chunks


class LocalHashingEmbeddings(Embeddings):
    """Fast, offline L2-normalized dense embeddings via 1-2 gram feature hashing."""

    def __init__(self, dimension: int = 1024) -> None:
        self.dimension = dimension
        self._vectorizer = (
            HashingVectorizer(
                n_features=dimension,
                ngram_range=(1, 2),
                alternate_sign=False,
                norm="l2",
                lowercase=True,
            )
            if HashingVectorizer is not None
            else None
        )

    def _fallback_embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype="float32")
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            idx = zlib.crc32(feat.encode("utf-8")) % self.dimension
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._vectorizer is not None:
            matrix = self._vectorizer.transform(texts).toarray().astype("float32")
            return matrix.tolist()
        return [self._fallback_embed_one(t).tolist() for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if self._vectorizer is not None:
            vec = self._vectorizer.transform([text]).toarray().astype("float32")[0]
            return vec.tolist()
        return self._fallback_embed_one(text).tolist()


class GeminiEmbeddings(Embeddings):
    """Google Gemini Embeddings wrapper implementing LangChain Embeddings."""

    def __init__(self, api_key: str, model: str = "models/text-embedding-004") -> None:
        self.api_key = api_key
        self.model = model

    def _embed_single(self, text: str, task_type: str) -> list[float]:
        try:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)
            res = genai.embed_content(model=self.model, content=text, task_type=task_type)
            values = res["embedding"]
        except ImportError:
            model_id = self.model if self.model.startswith("models/") else f"models/{self.model}"
            url = f"https://generativelanguage.googleapis.com/v1beta/{model_id}:embedContent"
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    url,
                    params={"key": self.api_key},
                    json={"content": {"parts": [{"text": text}]}, "taskType": task_type.upper()},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gemini Embeddings API error ({resp.status_code}): {resp.text}")
                values = resp.json()["embedding"]["values"]
        arr = np.asarray(values, dtype="float32")
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        return arr.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t, "retrieval_document") for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text, "retrieval_query")


class OpenAIEmbeddingsClient(Embeddings):
    """OpenAI Embeddings wrapper implementing LangChain Embeddings."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.api_key = api_key
        self.model = model

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/embeddings",
                headers=headers,
                json={"model": self.model, "input": texts},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenAI Embeddings API error ({resp.status_code}): {resp.text}")
            data = resp.json()["data"]
            vectors: list[list[float]] = []
            for item in sorted(data, key=lambda x: x["index"]):
                arr = np.asarray(item["embedding"], dtype="float32")
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                vectors.append(arr.tolist())
            return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


class FAISSVectorStore:
    """Persistent FAISS IndexFlatIP vector store with LangChain Document metadata."""

    def __init__(self, storage_dir: Path, embeddings: Embeddings, embedding_backend: str = "local") -> None:
        self.storage_dir = Path(storage_dir)
        try:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.storage_dir = Path(tempfile.gettempdir()) / "task2_vector_store"
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.embedding_backend = embedding_backend

        self._index_path = self.storage_dir / "index.faiss"
        self._chunks_path = self.storage_dir / "chunks.json"
        self._meta_path = self.storage_dir / "store_meta.json"

        self.index: Optional[faiss.IndexFlatIP] = None
        self.documents: list[Document] = []
        self.dimension: Optional[int] = None
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if self._index_path.exists() and self._chunks_path.exists() and self._meta_path.exists():
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if meta.get("embedding_backend") != self.embedding_backend:
                return
            self.index = faiss.read_index(str(self._index_path))
            self.dimension = meta.get("dimension")
            raw_chunks = json.loads(self._chunks_path.read_text(encoding="utf-8"))
            self.documents = [
                Document(page_content=item["page_content"], metadata=item["metadata"])
                for item in raw_chunks
            ]

    def _persist(self) -> None:
        if self.index is None or self.dimension is None:
            return
        try:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(self._index_path))
            serializable = [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in self.documents
            ]
            self._chunks_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
            self._meta_path.write_text(
                json.dumps(
                    {
                        "embedding_backend": self.embedding_backend,
                        "dimension": self.dimension,
                        "chunk_count": len(self.documents),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            # Serverless read-only filesystem: fallback to /tmp
            fallback_dir = Path(tempfile.gettempdir()) / "task2_vector_store"
            if self.storage_dir != fallback_dir:
                self.storage_dir = fallback_dir
                self._index_path = self.storage_dir / "index.faiss"
                self._chunks_path = self.storage_dir / "chunks.json"
                self._meta_path = self.storage_dir / "store_meta.json"
                self._persist()

    def add_documents(self, docs: list[Document]) -> int:
        if not docs:
            return 0
        texts = [d.page_content for d in docs]
        vectors = np.asarray(self.embeddings.embed_documents(texts), dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("Embedding model returned empty vectors.")

        dim = int(vectors.shape[1])
        if self.index is None or self.dimension != dim:
            self.index = faiss.IndexFlatIP(dim)
            self.dimension = dim
            self.documents = []

        self.index.add(vectors)
        self.documents.extend(docs)
        self._persist()
        return len(docs)

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        if self.index is None or not self.documents:
            return []
        q_vec = np.asarray([self.embeddings.embed_query(query)], dtype="float32")
        top_k = min(max(1, k), len(self.documents))
        scores, indices = self.index.search(q_vec, top_k)

        results: list[tuple[Document, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            results.append((self.documents[idx], float(score)))
        return results

    def clear(self) -> None:
        self.index = None
        self.documents = []
        self.dimension = None
        for path in (self._index_path, self._chunks_path, self._meta_path):
            if path.exists():
                path.unlink()

    def stats(self) -> dict[str, Any]:
        sources = sorted({str(d.metadata.get("source", "unknown")) for d in self.documents})
        pages_by_doc: dict[str, set[int]] = {}
        for d in self.documents:
            src = str(d.metadata.get("source", "unknown"))
            pages_by_doc.setdefault(src, set()).add(int(d.metadata.get("page", 1)))
        return {
            "document_count": len(sources),
            "documents": [
                {"source": src, "pages_indexed": sorted(pages_by_doc[src])}
                for src in sources
            ],
            "chunk_count": len(self.documents),
            "dimension": self.dimension or 0,
            "embedding_backend": self.embedding_backend,
        }

    def as_retriever(self, k: int = 4) -> "FAISSRetriever":
        return FAISSRetriever(vector_store=self, k=k)


class FAISSRetriever(BaseRetriever):
    """LangChain BaseRetriever backed by our local FAISS vector store."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: FAISSVectorStore
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        pairs = self.vector_store.similarity_search_with_score(query, k=self.k)
        enriched: list[Document] = []
        for doc, score in pairs:
            meta = dict(doc.metadata)
            meta["score"] = round(score, 4)
            enriched.append(Document(page_content=doc.page_content, metadata=meta))
        return enriched
