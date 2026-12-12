"""FastAPI web application for Structured LLM Prompt Pipeline & JSON Extractor."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from pipeline import (
    DEFAULT_MODELS,
    MissingAPIKeyError,
    PipelineError,
    SchemaValidationFailedError,
    StructuredExtractorPipeline,
    extract_text_from_bytes,
    get_provider_status,
    save_env_keys,
)
from prompts import DocumentType, build_extraction_prompt
from samples import SAMPLES
from schemas import DOCUMENT_SCHEMAS

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Structured LLM Prompt Pipeline & JSON Extractor",
    description="Parameterized Gemini/OpenAI/Offline prompt pipeline with strict Pydantic v2 JSON validation.",
    version="1.1.0",
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class PromptPreviewRequest(BaseModel):
    document_type: DocumentType
    document_text: str = ""
    include_few_shot: bool = True
    custom_instructions: str = ""


class EnvKeysRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None


def _recommended_provider(status: dict[str, bool]) -> str:
    if status.get("gemini"):
        return "gemini"
    if status.get("openai"):
        return "openai"
    return "local"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Serve the white-original structured extraction workspace."""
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
            "sample_invoice": SAMPLES["invoice"],
            "sample_resume": SAMPLES["resume"],
        },
    )


@app.get("/api/health")
async def health() -> dict:
    """Health and provider configuration status endpoint."""
    return {
        "status": "ok",
        "providers_configured": get_provider_status(),
        "supported_documents": list(DOCUMENT_SCHEMAS.keys()),
        "default_models": DEFAULT_MODELS,
    }


@app.post("/api/config/keys")
async def configure_keys(payload: EnvKeysRequest) -> dict:
    """Save Gemini and/or OpenAI API keys into Task 1/.env and reload environment."""
    status = save_env_keys(
        gemini_api_key=payload.gemini_api_key,
        openai_api_key=payload.openai_api_key,
    )
    return {
        "status": "saved",
        "providers_configured": status,
        "recommended_provider": _recommended_provider(status),
    }


@app.get("/api/samples/{doc_type}")
async def get_sample(doc_type: DocumentType) -> dict:
    """Return built-in unstructured sample text for invoice or resume."""
    return {"document_type": doc_type, "text": SAMPLES[doc_type]}


@app.post("/api/preview-prompt")
async def preview_prompt(payload: PromptPreviewRequest) -> dict:
    """Render the parameterized few-shot prompt and Pydantic JSON schema without calling an LLM."""
    text = payload.document_text.strip() or SAMPLES[payload.document_type]
    prompt_text, schema_dict = build_extraction_prompt(
        document_type=payload.document_type,
        document_text=text,
        include_few_shot=payload.include_few_shot,
        custom_instructions=payload.custom_instructions,
    )
    return {
        "document_type": payload.document_type,
        "schema_name": DOCUMENT_SCHEMAS[payload.document_type].__name__,
        "prompt": prompt_text,
        "json_schema": schema_dict,
    }


@app.post("/api/extract")
async def extract_document(
    document_type: DocumentType = Form(...),
    provider: str = Form("gemini"),
    model: str = Form(""),
    document_text: str = Form(""),
    include_few_shot: bool = Form(True),
    custom_instructions: str = Form(""),
    api_key: Optional[str] = Form(None),
    max_retries: int = Form(2),
    file: Optional[UploadFile] = File(None),
) -> JSONResponse:
    """Extract and strictly validate structured JSON from raw text or an uploaded file."""
    text_to_process = document_text.strip()

    if file is not None and file.filename:
        raw_bytes = await file.read()
        if raw_bytes:
            try:
                text_to_process = extract_text_from_bytes(file.filename, raw_bytes)
            except PipelineError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not text_to_process:
        raise HTTPException(
            status_code=400,
            detail="Please paste unstructured document text or upload a .txt / .pdf file.",
        )

    try:
        pipeline = StructuredExtractorPipeline(
            provider=provider,
            model=model or None,
            api_key=api_key,
            max_retries=max_retries,
        )
        result = pipeline.extract(
            document_type=document_type,
            document_text=text_to_process,
            include_few_shot=include_few_shot,
            custom_instructions=custom_instructions,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SchemaValidationFailedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (PipelineError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - runtime provider safeguard
        raise HTTPException(status_code=502, detail=f"LLM provider request failed: {exc}") from exc

    return JSONResponse(
        {
            "status": "validated",
            "document_type": result.document_type,
            "schema_name": DOCUMENT_SCHEMAS[result.document_type].__name__,
            "provider": result.provider,
            "model": result.model,
            "attempts": result.attempts,
            "elapsed_ms": result.elapsed_ms,
            "data": result.data,
            "prompt": result.prompt_preview,
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
