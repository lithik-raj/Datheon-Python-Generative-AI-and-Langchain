"""LangChain RetrievalQA Pipeline with strict source page citations and floating .env key management."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from rag_components import (
    FAISSVectorStore,
    GeminiEmbeddings,
    LocalHashingEmbeddings,
    OpenAIEmbeddingsClient,
    RecursiveCharacterTextSplitter,
    load_documents_from_bytes,
    load_documents_from_path,
)

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE_PATH = BASE_DIR / ".env"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "local": "faiss-grounded-synthesizer-v1",
}

_PLACEHOLDER_PREFIXES = ("your_", "replace_with", "changeme")


class RAGError(RuntimeError):
    """Base error for RAG indexing or Q&A execution."""


class MissingAPIKeyError(RAGError):
    """Raised when Gemini or OpenAI mode is selected without an API key."""


@dataclass
class CitationPassage:
    source: str
    page: int
    chunk_id: str
    score: float
    excerpt: str


@dataclass
class QAResult:
    question: str
    answer: str
    citations: list[CitationPassage]
    provider: str
    model: str
    embedding_backend: str
    elapsed_ms: int
    prompt_used: str


def _is_configured_secret(value: Optional[str]) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    return not cleaned.lower().startswith(_PLACEHOLDER_PREFIXES)


def get_provider_status() -> dict[str, bool]:
    """Return which API keys are configured in Task 2/.env or process env."""
    return {
        "gemini": _is_configured_secret(os.getenv("GEMINI_API_KEY"))
        or _is_configured_secret(os.getenv("GOOGLE_API_KEY")),
        "openai": _is_configured_secret(os.getenv("OPENAI_API_KEY")),
        "local": True,
    }


def save_env_keys(
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
) -> dict[str, bool]:
    """Persist GEMINI_API_KEY and/or OPENAI_API_KEY into Task 2/.env and reload environment."""
    existing: dict[str, str] = {}
    if ENV_FILE_PATH.exists():
        for raw_line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            existing[k.strip()] = v.strip()

    def _sanitize(val: str) -> str:
        return val.replace("\r", "").replace("\n", "").strip()

    if gemini_api_key is not None:
        cleaned = _sanitize(gemini_api_key)
        if cleaned:
            existing["GEMINI_API_KEY"] = cleaned
            os.environ["GEMINI_API_KEY"] = cleaned
        else:
            existing.pop("GEMINI_API_KEY", None)
            os.environ.pop("GEMINI_API_KEY", None)

    if openai_api_key is not None:
        cleaned = _sanitize(openai_api_key)
        if cleaned:
            existing["OPENAI_API_KEY"] = cleaned
            os.environ["OPENAI_API_KEY"] = cleaned
        else:
            existing.pop("OPENAI_API_KEY", None)
            os.environ.pop("OPENAI_API_KEY", None)

    lines = [
        "# API keys for Task 2 Document Q&A RAG Assistant",
        f"GEMINI_API_KEY={existing.get('GEMINI_API_KEY', '')}",
        f"OPENAI_API_KEY={existing.get('OPENAI_API_KEY', '')}",
    ]
    for extra_key, extra_val in existing.items():
        if extra_key not in {"GEMINI_API_KEY", "OPENAI_API_KEY"}:
            lines.append(f"{extra_key}={extra_val}")

    try:
        ENV_FILE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    except OSError:
        pass
    return get_provider_status()


RAG_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict Customer Document Q&A assistant. Answer the user's question ONLY using "
            "the retrieved context passages below. Every factual statement MUST include an inline "
            "citation in the exact format [Source: <filename>, Page <page>]. "
            "If the context does not contain enough information to answer, reply strictly: "
            "'I could not find that information in the loaded customer documents.' "
            "Do not extrapolate or use outside knowledge.",
        ),
        (
            "human",
            "RETRIEVED DOCUMENT CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}\n\nANSWER WITH CITATIONS:",
        ),
    ]
)


def _format_context_with_citations(docs: list[Document]) -> str:
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "document")
        page = doc.metadata.get("page", 1)
        score = doc.metadata.get("score", "")
        score_str = f" | score={score}" if score != "" else ""
        blocks.append(f"[{idx}] Source: {src}, Page {page}{score_str}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def _resolve_key(provider: str, explicit_key: Optional[str] = None) -> str:
    if provider == "gemini":
        candidates = (explicit_key, os.getenv("GEMINI_API_KEY"), os.getenv("GOOGLE_API_KEY"))
    else:
        candidates = (explicit_key, os.getenv("OPENAI_API_KEY"))
    for candidate in candidates:
        if _is_configured_secret(candidate):
            return (candidate or "").strip()
    env_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    raise MissingAPIKeyError(
        f"{provider.title()} API key not configured. Use the floating API Keys dock to save {env_name} to .env, "
        "or switch to 'Local FAISS RAG (Offline)'."
    )


def _call_gemini_qa(prompt_text: str, model_name: str, api_key: Optional[str]) -> str:
    key = _resolve_key("gemini", api_key)
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=genai.GenerationConfig(temperature=0.1),
        )
        resp = model.generate_content(prompt_text)
        text = getattr(resp, "text", None)
    except ImportError:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {"temperature": 0.1},
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, params={"key": key}, json=payload)
            if resp.status_code >= 400:
                raise RAGError(f"Gemini API error ({resp.status_code}): {resp.text}")
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content", {}).get("parts") or []) if candidates else []
            text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RAGError("Gemini returned an empty answer.")
    return text.strip()


def _call_openai_qa(prompt_text: str, model_name: str, api_key: Optional[str]) -> str:
    key = _resolve_key("openai", api_key)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    with httpx.Client(timeout=60.0) as client:
        resp = client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
        if resp.status_code >= 400:
            raise RAGError(f"OpenAI API error ({resp.status_code}): {resp.text}")
        return resp.json()["choices"][0]["message"]["content"].strip()


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when", "where", "who", "which",
    "how", "many", "much", "do", "does", "did", "can", "could", "for", "of", "to", "in",
    "on", "at", "by", "with", "and", "or", "be", "have", "has", "if", "it", "this", "that",
}


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def _local_grounded_synthesize(question: str, docs: list[Document]) -> str:
    """Synthesize a concise, strictly cited answer directly from retrieved FAISS chunks."""
    if not docs:
        return "I could not find that information in the loaded customer documents."

    q_tokens = _tokenize_keywords(question)
    if not q_tokens:
        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))

    scored_sentences: list[tuple[float, str, str, int]] = []
    for rank, doc in enumerate(docs):
        src = str(doc.metadata.get("source", "document"))
        page = int(doc.metadata.get("page", 1))
        chunk_score = float(doc.metadata.get("score", 0.0))

        # Unwrap soft PDF line breaks before splitting into sentences/bullets
        normalized_content = re.sub(r"\n(?!\s*(?:\d+\.|-|Q:|A:|Section\b))", " ", doc.page_content)
        raw_segments = re.split(r"(?<=[.!?])\s+|\n+", normalized_content)
        for seg in raw_segments:
            cleaned = seg.strip()
            if len(cleaned) < 12:
                continue
            seg_tokens = _tokenize_keywords(cleaned)
            overlap = len(q_tokens & seg_tokens)
            if overlap == 0:
                continue
            relevance = overlap / max(1.0, len(q_tokens) ** 0.5) + chunk_score * 0.5 - rank * 0.02
            scored_sentences.append((relevance, cleaned, src, page))

    if not scored_sentences:
        return "I could not find that information in the loaded customer documents."

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    top_score = scored_sentences[0][0]
    if top_score < 0.35:
        return "I could not find that information in the loaded customer documents."

    chosen: list[str] = []
    seen_text: set[str] = set()
    for _, sentence, src, page in scored_sentences:
        norm_s = sentence.lower()
        if norm_s in seen_text:
            continue
        seen_text.add(norm_s)
        chosen.append(f"{sentence} [Source: {src}, Page {page}]")
        if len(chosen) >= 3:
            break

    return " ".join(chosen)


AnswerCallable = Callable[[str, str, Optional[str]], str]


class DocumentRAGPipeline:
    """End-to-end LangChain + FAISS Customer Document Q&A RAG system."""

    def __init__(
        self,
        storage_dir: Path = VECTOR_STORE_DIR,
        embedding_backend: str = "local",
        api_key: Optional[str] = None,
        answer_callable: Optional[AnswerCallable] = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.embedding_backend = embedding_backend.lower()
        self.api_key = api_key
        self._custom_answer_callable = answer_callable
        self.vector_store = self._build_store(self.embedding_backend, api_key)

    def _build_store(self, backend: str, api_key: Optional[str]) -> FAISSVectorStore:
        if backend == "gemini":
            embeddings = GeminiEmbeddings(api_key=_resolve_key("gemini", api_key))
        elif backend == "openai":
            embeddings = OpenAIEmbeddingsClient(api_key=_resolve_key("openai", api_key))
        else:
            embeddings = LocalHashingEmbeddings(dimension=1024)
        return FAISSVectorStore(self.storage_dir, embeddings=embeddings, embedding_backend=backend)

    def ingest_files(
        self,
        files: list[tuple[str, bytes]],
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        replace_existing: bool = False,
    ) -> dict[str, Any]:
        """Load PDF/TXT/DOCX bytes, split recursively, embed, and store in FAISS."""
        if not files:
            raise RAGError("No files provided for ingestion.")

        if replace_existing:
            self.vector_store.clear()

        raw_docs: list[Document] = []
        for filename, content in files:
            raw_docs.extend(load_documents_from_bytes(filename, content))

        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = splitter.split_documents(raw_docs)
        added = self.vector_store.add_documents(chunks)
        stats = self.vector_store.stats()
        stats["added_chunks"] = added
        stats["pages_loaded"] = len(raw_docs)
        return stats

    def ingest_local_path(
        self,
        path: str | Path,
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        replace_existing: bool = False,
    ) -> dict[str, Any]:
        docs = load_documents_from_path(path)
        if replace_existing:
            self.vector_store.clear()
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = splitter.split_documents(docs)
        added = self.vector_store.add_documents(chunks)
        stats = self.vector_store.stats()
        stats["added_chunks"] = added
        stats["pages_loaded"] = len(docs)
        return stats

    def clear_index(self) -> dict[str, Any]:
        self.vector_store.clear()
        return self.vector_store.stats()

    def list_chunks(self, limit: int = 100) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": d.metadata.get("chunk_id", ""),
                "source": d.metadata.get("source", ""),
                "page": d.metadata.get("page", 1),
                "content": d.page_content,
            }
            for d in self.vector_store.documents[:limit]
        ]

    def ask(
        self,
        question: str,
        *,
        provider: str = "local",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        top_k: int = 4,
    ) -> QAResult:
        """Retrieve relevant FAISS chunks via LangChain retriever and answer with page citations."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise RAGError("Please enter a question about your loaded customer documents.")

        if not self.vector_store.documents:
            raise RAGError("No customer documents are indexed yet. Upload a PDF/TXT or load the sample PDF first.")

        normalized_provider = provider.strip().lower()
        if normalized_provider not in {"gemini", "openai", "local"}:
            raise ValueError(f"Unsupported provider '{provider}'. Choose 'gemini', 'openai', or 'local'.")

        resolved_model = (model or "").strip() or DEFAULT_MODELS[normalized_provider]
        started = time.perf_counter()

        retriever = self.vector_store.as_retriever(k=top_k)

        def _build_prompt_value(inputs: dict[str, Any]) -> dict[str, Any]:
            docs: list[Document] = inputs["docs"]
            context_str = _format_context_with_citations(docs)
            prompt_val = RAG_PROMPT_TEMPLATE.format_prompt(context=context_str, question=inputs["question"])
            return {
                "docs": docs,
                "prompt_text": prompt_val.to_string(),
                "question": inputs["question"],
            }

        def _generate_answer(payload: dict[str, Any]) -> dict[str, Any]:
            docs = payload["docs"]
            prompt_text = payload["prompt_text"]
            if self._custom_answer_callable is not None:
                answer = self._custom_answer_callable(prompt_text, resolved_model, api_key)
            elif normalized_provider == "gemini":
                answer = _call_gemini_qa(prompt_text, resolved_model, api_key)
            elif normalized_provider == "openai":
                answer = _call_openai_qa(prompt_text, resolved_model, api_key)
            else:
                answer = _local_grounded_synthesize(payload["question"], docs)
            payload["answer"] = answer
            return payload

        # LangChain LCEL RetrievalQA chain
        retrieval_qa_chain = (
            RunnableLambda(lambda q: {"question": q, "docs": retriever.invoke(q)})
            | RunnableLambda(_build_prompt_value)
            | RunnableLambda(_generate_answer)
        )

        output = retrieval_qa_chain.invoke(cleaned_q)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        citations = [
            CitationPassage(
                source=str(doc.metadata.get("source", "document")),
                page=int(doc.metadata.get("page", 1)),
                chunk_id=str(doc.metadata.get("chunk_id", "")),
                score=float(doc.metadata.get("score", 0.0)),
                excerpt=doc.page_content,
            )
            for doc in output["docs"]
        ]

        return QAResult(
            question=cleaned_q,
            answer=output["answer"],
            citations=citations,
            provider=normalized_provider,
            model=resolved_model,
            embedding_backend=self.embedding_backend,
            elapsed_ms=elapsed_ms,
            prompt_used=output["prompt_text"],
        )
