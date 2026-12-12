"""FastAPI server for Task 3: Multi-Tool Autonomous AI Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from agent import (
    AgentError,
    DEFAULT_MODELS,
    MissingAPIKeyError,
    MultiToolAgent,
    get_provider_status,
    save_env_keys,
)
from tools import WORKSPACE_DIR, get_tool_specs, list_workspace_files, read_workspace_file, save_workspace_file

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Multi-Tool Autonomous AI Agent (Task 3)",
    description="LangChain ReAct agent with Web Search (DuckDuckGo/Tavily), Safe Python Calculator, and Local File Reader.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class AgentRunRequest(BaseModel):
    query: str
    provider: str = "local"
    model: str = ""
    api_key: Optional[str] = None
    max_steps: int = 6


class EnvKeysRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None


def _recommended_provider(status: dict[str, bool]) -> str:
    if status.get("gemini"):
        return "gemini"
    if status.get("openai"):
        return "openai"
    return "local"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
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
            "tool_specs": get_tool_specs(),
            "workspace_files": list_workspace_files(),
        },
    )


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "providers_configured": get_provider_status(),
        "tools": [t["name"] for t in get_tool_specs()],
        "workspace_files": list_workspace_files(),
    }


@app.get("/api/files")
async def get_files() -> dict:
    return {"files": list_workspace_files()}


@app.get("/api/files/{filename}")
async def preview_file(filename: str) -> JSONResponse:
    try:
        raw_json = read_workspace_file(filename)
        import json

        return JSONResponse(json.loads(raw_json))
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/files")
async def upload_workspace_file(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename missing.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        safe_name = save_workspace_file(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "uploaded", "filename": safe_name, "files": list_workspace_files()}


@app.post("/api/config/keys")
async def configure_keys(payload: EnvKeysRequest) -> dict:
    status = save_env_keys(
        gemini_api_key=payload.gemini_api_key,
        openai_api_key=payload.openai_api_key,
        tavily_api_key=payload.tavily_api_key,
    )
    return {
        "status": "saved",
        "providers_configured": status,
        "recommended_provider": _recommended_provider(status),
    }


@app.post("/api/run")
async def run_agent(payload: AgentRunRequest) -> JSONResponse:
    try:
        agent = MultiToolAgent(
            provider=payload.provider,
            model=payload.model or None,
            api_key=payload.api_key,
            max_steps=payload.max_steps,
        )
        result = agent.run(payload.query)
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (AgentError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc

    return JSONResponse(
        {
            "query": result.query,
            "provider": result.provider,
            "model": result.model,
            "tools_used": result.tools_used,
            "elapsed_ms": result.elapsed_ms,
            "steps": [
                {
                    "step_number": s.step_number,
                    "thought": s.thought,
                    "action": s.action,
                    "action_input": s.action_input,
                    "observation": s.observation,
                }
                for s in result.steps
            ],
            "final_answer": result.final_answer,
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8003, reload=False)
