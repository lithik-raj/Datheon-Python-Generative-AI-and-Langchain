"""FastAPI web application for Customer Document Q&A RAG Assistant (Task 2)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from rag_pipeline import (
    DEFAULT_MODELS,
    DocumentRAGPipeline,
    MissingAPIKeyError,
    RAGError,
    get_provider_status,
    save_env_keys,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"

rag_pipeline = DocumentRAGPipeline()
_sample_initialized = False


def _ensure_sample_indexed() -> None:
    global _sample_initialized
    if _sample_initialized:
        return
    _sample_initialized = True
    sample_pdf = SAMPLES_DIR / "customer_sla_handbook.pdf"
    if not rag_pipeline.vector_store.documents and sample_pdf.exists():
        rag_pipeline.ingest_local_path(sample_pdf, chunk_size=500, chunk_overlap=100)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-index the sample 4-page customer SLA PDF if the FAISS store is currently empty
    _ensure_sample_indexed()
    yield


app = FastAPI(
    title="Customer Document Q&A Assistant (RAG + FAISS)",
    description="LangChain + RecursiveCharacterTextSplitter + FAISS vector RAG with strict source page citations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class AskRequest(BaseModel):
    question: str
    provider: str = "local"
    model: str = ""
    api_key: Optional[str] = None
    top_k: int = 4


class EnvKeysRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None


class SampleIngestRequest(BaseModel):
    sample_name: str = "sla_pdf"
    chunk_size: int = 500
    chunk_overlap: int = 100
    replace_existing: bool = False


def _recommended_provider(status: dict[str, bool]) -> str:
    if status.get("gemini"):
        return "gemini"
    if status.get("openai"):
        return "openai"
    return "local"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Serve the original editorial customer document Q&A workbench."""
    _ensure_sample_indexed()
    status = get_provider_status()
    default_provider = _recommended_provider(status)
    root_path = request.scope.get("root_path", "").rstrip("/")
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "root_path": root_path,
            "provider_status": status,
            "default_provider": default_provider,
            "default_models": DEFAULT_MODELS,
            "index_stats": rag_pipeline.vector_store.stats(),
        },
    )


@app.get("/api/health")
async def health() -> dict:
    _ensure_sample_indexed()
    return {
        "status": "ok",
        "providers_configured": get_provider_status(),
        "index_stats": rag_pipeline.vector_store.stats(),
    }


@app.get("/api/stats")
async def get_stats() -> dict:
    _ensure_sample_indexed()
    return {
        "index_stats": rag_pipeline.vector_store.stats(),
        "chunks_preview": rag_pipeline.list_chunks(limit=60),
    }


@app.post("/api/config/keys")
async def configure_keys(payload: EnvKeysRequest) -> dict:
    """Save GEMINI_API_KEY and/or OPENAI_API_KEY into Task 2/.env."""
    status = save_env_keys(
        gemini_api_key=payload.gemini_api_key,
        openai_api_key=payload.openai_api_key,
    )
    return {
        "status": "saved",
        "providers_configured": status,
        "recommended_provider": _recommended_provider(status),
    }


@app.post("/api/ingest")
async def ingest_documents(
    files: list[UploadFile] = File(...),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(100),
    replace_existing: bool = Form(False),
) -> JSONResponse:
    """Upload custom customer PDF/TXT/DOCX documents, split recursively, and index in FAISS."""
    if not files:
        raise HTTPException(status_code=400, detail="Please attach at least one PDF, DOCX, TXT, or MD file.")

    loaded_files: list[tuple[str, bytes]] = []
    for f in files:
        if not f.filename:
            continue
        raw = await f.read()
        if raw:
            loaded_files.append((f.filename, raw))

    if not loaded_files:
        raise HTTPException(status_code=400, detail="Uploaded files were empty.")

    try:
        stats = rag_pipeline.ingest_files(
            loaded_files,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            replace_existing=replace_existing,
        )
    except (ValueError, RAGError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(
        {
            "status": "indexed",
            "index_stats": stats,
            "chunks_preview": rag_pipeline.list_chunks(limit=60),
        }
    )


@app.post("/api/ingest-sample")
async def ingest_sample(payload: SampleIngestRequest) -> dict:
    """Load one of the built-in customer sample documents into the FAISS vector store."""
    sample_map = {
        "sla_pdf": SAMPLES_DIR / "customer_sla_handbook.pdf",
        "billing_faq": SAMPLES_DIR / "customer_billing_faq.txt",
    }
    target = sample_map.get(payload.sample_name)
    if target is None or not target.exists():
        raise HTTPException(status_code=404, detail=f"Sample '{payload.sample_name}' not found.")

    try:
        stats = rag_pipeline.ingest_local_path(
            target,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            replace_existing=payload.replace_existing,
        )
    except (ValueError, RAGError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "indexed",
        "sample_loaded": target.name,
        "index_stats": stats,
        "chunks_preview": rag_pipeline.list_chunks(limit=60),
    }


@app.post("/api/clear")
async def clear_vector_store() -> dict:
    stats = rag_pipeline.clear_index()
    return {"status": "cleared", "index_stats": stats, "chunks_preview": []}


@app.post("/api/ask")
async def ask_question(payload: AskRequest) -> JSONResponse:
    """Answer a question strictly from indexed FAISS chunks with source page citations."""
    _ensure_sample_indexed()
    try:
        result = rag_pipeline.ask(
            payload.question,
            provider=payload.provider,
            model=payload.model or None,
            api_key=payload.api_key,
            top_k=payload.top_k,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RAGError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=502, detail=f"RAG answer generation failed: {exc}") from exc

    return JSONResponse(
        {
            "question": result.question,
            "answer": result.answer,
            "provider": result.provider,
            "model": result.model,
            "embedding_backend": result.embedding_backend,
            "elapsed_ms": result.elapsed_ms,
            "prompt_used": result.prompt_used,
            "citations": [
                {
                    "source": c.source,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                    "score": round(c.score, 4),
                    "excerpt": c.excerpt,
                }
                for c in result.citations
            ],
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8002, reload=False)
