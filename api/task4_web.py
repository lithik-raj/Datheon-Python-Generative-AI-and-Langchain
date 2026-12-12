"""FastAPI SSE Web Adapter for Task 4: Conversational Streaming RAG & ReAct Agent."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
TASK4_DIR = ROOT_DIR / "Task 4"
if str(TASK4_DIR) not in sys.path:
    sys.path.insert(0, str(TASK4_DIR))

from agent_engine import ConversationalOrchestrator, list_workspace_files  # noqa: E402
from rag_engine import (  # noqa: E402
    DEFAULT_MODELS,
    ENV_FILE_PATH,
    MissingAPIKeyError,
    RAGError,
    StreamingDocumentRAG,
    VECTOR_STORE_DIR,
    is_configured_secret,
)
from sample_builder import ensure_sample_pdf  # noqa: E402

SAMPLES_DIR = TASK4_DIR / "samples"

rag_engine = StreamingDocumentRAG(storage_dir=VECTOR_STORE_DIR)
orchestrator = ConversationalOrchestrator(rag_engine)
_sample_loaded = False


def _ensure_samples_loaded() -> None:
    global _sample_loaded
    if _sample_loaded:
        return
    _sample_loaded = True
    if rag_engine.stats().get("chunk_count", 0) == 0:
        sample_pdf = SAMPLES_DIR / "customer_sla_handbook.pdf"
        if not sample_pdf.exists():
            try:
                sample_pdf = ensure_sample_pdf(sample_pdf)
            except OSError:
                pass
        sample_faq = SAMPLES_DIR / "customer_billing_faq.txt"
        paths = [p for p in (sample_pdf, sample_faq) if p.exists()]
        if paths:
            rag_engine.ingest_paths(paths, chunk_size=500, chunk_overlap=100)


def _get_provider_status() -> dict[str, bool]:
    return {
        "gemini": is_configured_secret(os.getenv("GEMINI_API_KEY"))
        or is_configured_secret(os.getenv("GOOGLE_API_KEY")),
        "openai": is_configured_secret(os.getenv("OPENAI_API_KEY")),
        "tavily": is_configured_secret(os.getenv("TAVILY_API_KEY")),
        "local": True,
    }


def _save_env_keys(
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    tavily_api_key: Optional[str] = None,
) -> dict[str, bool]:
    existing: dict[str, str] = {}
    if ENV_FILE_PATH.exists():
        for raw_line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            existing[k.strip()] = v.strip()

    def _apply(name: str, val: Optional[str]) -> None:
        if val is None:
            return
        cleaned = val.replace("\r", "").replace("\n", "").strip()
        if cleaned:
            existing[name] = cleaned
            os.environ[name] = cleaned
        else:
            existing.pop(name, None)
            os.environ.pop(name, None)

    _apply("GEMINI_API_KEY", gemini_api_key)
    _apply("OPENAI_API_KEY", openai_api_key)
    _apply("TAVILY_API_KEY", tavily_api_key)

    lines = [
        "# Optional API keys for Task 4 Streaming LangChain RAG + ReAct Agent UI",
        f"GEMINI_API_KEY={existing.get('GEMINI_API_KEY', '')}",
        f"OPENAI_API_KEY={existing.get('OPENAI_API_KEY', '')}",
        f"TAVILY_API_KEY={existing.get('TAVILY_API_KEY', '')}",
    ]
    try:
        ENV_FILE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    except OSError:
        pass
    return _get_provider_status()


class ChatRequest(BaseModel):
    query: str
    mode: str = "Hybrid Auto (RAG + Agent)"
    provider: str = "local"
    model: str = ""
    top_k: int = 4
    chat_history: list[dict[str, Any]] = []


class EnvKeysRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None


app = FastAPI(
    title="Task 4 — Streaming Conversational RAG & ReAct Agent",
    description="FastAPI SSE Web UI powered by Task 4's LangChain StreamingDocumentRAG & ConversationalOrchestrator.",
    version="1.0.0",
    redirect_slashes=False,
)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    _ensure_samples_loaded()
    root_path = request.scope.get("root_path", "").rstrip("/")
    status = _get_provider_status()
    stats = rag_engine.stats()
    ws_files = list_workspace_files()
    html = _RENDER_HTML(root_path, status, stats, ws_files)
    return HTMLResponse(html)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    _ensure_samples_loaded()
    return {
        "status": "ok",
        "providers_configured": _get_provider_status(),
        "index_stats": rag_engine.stats(),
        "workspace_files": list_workspace_files(),
    }


@app.post("/api/config/keys")
async def configure_keys(payload: EnvKeysRequest) -> dict[str, Any]:
    status = _save_env_keys(
        gemini_api_key=payload.gemini_api_key,
        openai_api_key=payload.openai_api_key,
        tavily_api_key=payload.tavily_api_key,
    )
    return {"status": "saved", "providers_configured": status}


@app.post("/api/ingest")
async def ingest_files(
    files: list[UploadFile] = File(...),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(100),
    replace_existing: bool = Form(False),
) -> JSONResponse:
    loaded: list[tuple[str, bytes]] = []
    for f in files:
        if not f.filename:
            continue
        raw = await f.read()
        if raw:
            loaded.append((f.filename, raw))
    if not loaded:
        raise HTTPException(status_code=400, detail="Please attach at least one non-empty document.")
    try:
        stats = rag_engine.ingest_bytes(
            loaded,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            replace_existing=replace_existing,
        )
    except (ValueError, RAGError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"status": "indexed", "index_stats": stats})


@app.post("/api/reload-samples")
async def reload_samples() -> dict[str, Any]:
    sample_pdf = SAMPLES_DIR / "customer_sla_handbook.pdf"
    if not sample_pdf.exists():
        sample_pdf = ensure_sample_pdf(sample_pdf)
    sample_faq = SAMPLES_DIR / "customer_billing_faq.txt"
    rag_engine.clear_index()
    stats = rag_engine.ingest_paths([sample_pdf, sample_faq], chunk_size=500, chunk_overlap=100)
    return {"status": "reloaded", "index_stats": stats}


@app.post("/api/chat-stream")
async def chat_stream(payload: ChatRequest) -> StreamingResponse:
    _ensure_samples_loaded()
    try:
        token_iter, meta = orchestrator.run_and_stream(
            payload.query,
            mode=payload.mode,
            provider=payload.provider,
            model=payload.model or None,
            chat_history=payload.chat_history,
            top_k=payload.top_k,
            stream_delay=0.008,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RAGError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Execution failed: {exc}") from exc

    serializable_meta = {
        "route": meta.get("route"),
        "provider": meta.get("provider"),
        "model": meta.get("model"),
        "tools_used": meta.get("tools_used", []),
        "elapsed_ms": meta.get("elapsed_ms", 0),
        "citations": [
            {
                "source": c.source,
                "page": c.page,
                "chunk_id": c.chunk_id,
                "score": round(c.score, 4),
                "excerpt": c.excerpt,
            }
            for c in meta.get("citations", [])
        ],
        "agent_steps": [
            {
                "step_number": s.step_number,
                "thought": s.thought,
                "action": s.action,
                "action_input": s.action_input,
                "observation": s.observation,
            }
            for s in meta.get("agent_steps", [])
        ],
    }

    def event_generator():
        yield f"event: meta\ndata: {json.dumps(serializable_meta)}\n\n"
        try:
            for tok in token_iter:
                yield f"event: token\ndata: {json.dumps({'token': tok})}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _RENDER_HTML(
    root_path: str,
    status: dict[str, bool],
    stats: dict[str, Any],
    ws_files: list[dict[str, Any]],
) -> str:
    default_provider = "gemini" if status.get("gemini") else ("openai" if status.get("openai") else "local")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Task 4 — Streaming Conversational RAG &amp; ReAct Agent</title>
  <style>
    :root {{
      --bg: #ffffff;
      --surface: #f8fafc;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --accent: #0f172a;
      --accent-soft: #eff6ff;
      --blue: #2563eb;
      --green: #16a34a;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .shell {{
      max-width: 1260px;
      margin: 0 auto;
      padding: 20px 24px 72px;
    }}
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 20px;
    }}
    .kicker {{
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--blue);
    }}
    h1 {{ margin: 4px 0 4px; font-size: 24px; letter-spacing: -0.02em; }}
    .lead {{ margin: 0; color: var(--muted); font-size: 14px; }}
    .top-actions {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    .btn-link, button {{
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      border-radius: 8px;
      padding: 8px 14px;
      cursor: pointer;
      border: 1px solid var(--border);
      background: #ffffff;
      color: var(--text);
      text-decoration: none;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    button:hover, .btn-link:hover {{ background: var(--surface); border-color: #cbd5e1; }}
    .btn-primary {{
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }}
    .btn-primary:hover {{ background: #1e293b; border-color: #1e293b; }}
    .btn-primary:disabled {{ opacity: 0.55; cursor: not-allowed; }}
    .grid {{
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 22px;
      align-items: start;
    }}
    @media (max-width: 940px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }}
    .panel h2 {{ font-size: 14px; margin: 0 0 12px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    label {{ display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin: 10px 0 4px; }}
    select, input[type="text"], input[type="number"], input[type="password"] {{
      width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      font-size: 13px;
      color: var(--text);
    }}
    .stats-row {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin: 12px 0;
    }}
    .stat-box {{
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px;
      text-align: center;
    }}
    .stat-box span {{ display: block; font-size: 11px; color: var(--muted); }}
    .stat-box strong {{ font-size: 16px; }}
    .ws-list {{
      list-style: none;
      padding: 0;
      margin: 8px 0 0;
      font-size: 12px;
      color: var(--muted);
    }}
    .ws-list li {{
      display: flex;
      justify-content: space-between;
      padding: 4px 0;
      border-bottom: 1px dashed var(--border);
    }}
    .chat-card {{
      border: 1px solid var(--border);
      border-radius: 12px;
      background: #ffffff;
      display: flex;
      flex-direction: column;
      min-height: 600px;
    }}
    .chat-header {{
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      background: var(--surface);
      border-radius: 12px 12px 0 0;
    }}
    .chips {{
      padding: 12px 16px 0;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .chip {{
      font-size: 12px;
      font-weight: 500;
      padding: 5px 10px;
      border-radius: 999px;
      background: var(--surface);
    }}
    .messages {{
      flex: 1;
      padding: 16px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
      max-height: 520px;
    }}
    .msg {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .msg-user {{
      background: #f1f5f9;
      align-self: flex-end;
      max-width: 82%;
    }}
    .msg-assistant {{
      background: #ffffff;
      align-self: stretch;
    }}
    .msg-role {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 4px;
      display: flex;
      justify-content: space-between;
      gap: 8px;
    }}
    .msg-body {{ white-space: pre-wrap; font-size: 14px; }}
    details.trace {{
      margin-top: 10px;
      border-top: 1px solid var(--border);
      padding-top: 8px;
      font-size: 12px;
    }}
    details.trace summary {{ cursor: pointer; font-weight: 600; color: var(--blue); }}
    .trace-item {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      margin-top: 8px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .composer {{
      padding: 14px 16px;
      border-top: 1px solid var(--border);
      display: flex;
      gap: 10px;
    }}
    .composer input {{ flex: 1; }}
    .notice {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
    .dot {{
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #cbd5e1;
      margin-right: 6px;
    }}
    .dot-on {{ background: var(--green); }}
    .keys-popover {{
      position: fixed;
      right: 24px;
      bottom: 68px;
      width: 320px;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      box-shadow: 0 12px 32px rgba(15, 23, 42, 0.12);
      z-index: 40;
    }}
    .keys-pill {{
      position: fixed;
      right: 24px;
      bottom: 20px;
      box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
      z-index: 40;
    }}
    .hidden {{ display: none; }}
  </style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div>
        <div class="kicker">Datheon Internship · Task 4 · LangChain Streaming RAG &amp; Agent</div>
        <h1>Conversational Streaming RAG &amp; ReAct Agent</h1>
        <p class="lead">
          Web SSE live demo powered by Task 4's <code>StreamingDocumentRAG</code> &amp; <code>ConversationalOrchestrator</code> (original Streamlit app in <code>Task 4/app.py</code>).
        </p>
      </div>
      <div class="top-actions">
        <a class="btn-link" href="../">← All 4 Tasks Portal</a>
        <button type="button" id="downloadMdBtn">Export Markdown</button>
        <button type="button" id="clearChatBtn">Clear Chat</button>
      </div>
    </header>

    <div class="grid">
      <aside class="panel">
        <h2>Pipeline Controls</h2>
        <label for="modeSelect">Orchestration Mode</label>
        <select id="modeSelect">
          <option value="Hybrid Auto (RAG + Agent)">Hybrid Auto (RAG + Agent)</option>
          <option value="Document RAG (FAISS)">Document RAG (FAISS)</option>
          <option value="ReAct Multi-Tool Agent">ReAct Multi-Tool Agent</option>
        </select>

        <label for="providerSelect">LLM Provider</label>
        <select id="providerSelect">
          <option value="local" {"selected" if default_provider == "local" else ""}>Local Grounded Engine (Offline)</option>
          <option value="gemini" {"selected" if default_provider == "gemini" else ""}>Google Gemini</option>
          <option value="openai" {"selected" if default_provider == "openai" else ""}>OpenAI</option>
        </select>

        <label for="modelInput">Model</label>
        <input id="modelInput" type="text" value="{DEFAULT_MODELS.get(default_provider, '')}" />

        <label for="topKInput">Top-K Citations</label>
        <input id="topKInput" type="number" min="1" max="8" value="4" />

        <hr style="border:none;border-top:1px solid var(--border);margin:14px 0;" />
        <h2>FAISS Knowledge Base</h2>
        <div class="stats-row">
          <div class="stat-box"><span>Docs</span><strong id="statDocs">{stats.get('document_count', 0)}</strong></div>
          <div class="stat-box"><span>Chunks</span><strong id="statChunks">{stats.get('chunk_count', 0)}</strong></div>
          <div class="stat-box"><span>Dim</span><strong id="statDim">{stats.get('dimension', 0)}</strong></div>
        </div>

        <form id="uploadForm">
          <label for="uploadFiles">Upload Custom Docs (PDF/DOCX/TXT/MD)</label>
          <input id="uploadFiles" type="file" multiple />
          <div style="display:flex;gap:8px;margin-top:8px;">
            <button type="submit" style="flex:1;">Index Files</button>
            <button type="button" id="reloadSamplesBtn">Reload Samples</button>
          </div>
          <p id="ingestMsg" class="notice hidden"></p>
        </form>

        <hr style="border:none;border-top:1px solid var(--border);margin:14px 0;" />
        <h2>Agent Workspace Files</h2>
        <ul class="ws-list">
          {"".join(f"<li><span>{f['name']}</span><span>{f['size_bytes']} B</span></li>" for f in ws_files) or "<li>No workspace files</li>"}
        </ul>
      </aside>

      <section class="chat-card">
        <div class="chat-header">
          <div><strong>Streaming Session</strong> · <span id="routeBadge" class="notice">Ready</span></div>
          <div class="notice">Token-by-token SSE via FastAPI + LangChain</div>
        </div>
        <div class="chips">
          <button type="button" class="chip" data-q="What is the 30 day refund policy and SLA uptime guarantee?">SLA &amp; 30-day refund</button>
          <button type="button" class="chip" data-q="Read project_budget.json and calculate what percentage of the budget remains.">Budget % calculation</button>
          <button type="button" class="chip" data-q="Summarize vendor_pricing_notes.txt and compute 18% GST on 45000.">Vendor notes + 18% GST</button>
        </div>
        <div id="messages" class="messages">
          <div class="msg msg-assistant">
            <div class="msg-role"><span>System Ready</span><span>FAISS + ReAct</span></div>
            <div class="msg-body">Ask a document question for grounded FAISS citations, or a multi-step math/file/web task for the ReAct tool agent.</div>
          </div>
        </div>
        <form id="chatForm" class="composer">
          <input id="queryInput" type="text" placeholder="Ask about customer SLA, budgets, or run a calculation..." required />
          <button type="submit" id="sendBtn" class="btn-primary">Stream Answer</button>
        </form>
      </section>
    </div>

    <div id="keysPopover" class="keys-popover hidden">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong>Optional LLM Keys</strong>
        <button type="button" id="closeKeysBtn" style="padding:2px 8px;">×</button>
      </div>
      <label for="gemKey">GEMINI_API_KEY</label>
      <input id="gemKey" type="password" placeholder="AIza..." />
      <label for="oaiKey">OPENAI_API_KEY</label>
      <input id="oaiKey" type="password" placeholder="sk-..." />
      <label for="tavKey">TAVILY_API_KEY</label>
      <input id="tavKey" type="password" placeholder="tvly-..." />
      <button type="button" id="saveKeysBtn" class="btn-primary" style="width:100%;margin-top:10px;">Save Keys</button>
      <p id="keysMsg" class="notice hidden"></p>
    </div>
    <button type="button" id="keysPill" class="keys-pill">
      <span id="keysDot" class="dot {"dot-on" if (status.get("gemini") or status.get("openai")) else ""}"></span>API Keys · Gemini / OpenAI
    </button>
  </div>

  <script>
    const API_BASE = {json.dumps(root_path)};
    const DEFAULT_MODELS = {json.dumps(DEFAULT_MODELS)};
    const messagesEl = document.getElementById("messages");
    const chatForm = document.getElementById("chatForm");
    const queryInput = document.getElementById("queryInput");
    const sendBtn = document.getElementById("sendBtn");
    const modeSelect = document.getElementById("modeSelect");
    const providerSelect = document.getElementById("providerSelect");
    const modelInput = document.getElementById("modelInput");
    const topKInput = document.getElementById("topKInput");
    const routeBadge = document.getElementById("routeBadge");

    let chatHistory = [];

    function esc(v) {{
      return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }}

    providerSelect.addEventListener("change", () => {{
      modelInput.value = DEFAULT_MODELS[providerSelect.value] || "";
    }});

    document.querySelectorAll(".chip").forEach((chip) => {{
      chip.addEventListener("click", () => {{
        queryInput.value = chip.dataset.q;
        chatForm.requestSubmit();
      }});
    }});

    document.getElementById("clearChatBtn").addEventListener("click", () => {{
      chatHistory = [];
      messagesEl.innerHTML = "";
    }});

    document.getElementById("downloadMdBtn").addEventListener("click", () => {{
      const md = chatHistory.map((m) => `## ${{m.role.toUpperCase()}}\\n\\n${{m.content}}`).join("\\n\\n");
      const blob = new Blob([md || "# Empty session"], {{ type: "text/markdown" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "task4-transcript.md";
      a.click();
    }});

    document.getElementById("reloadSamplesBtn").addEventListener("click", async () => {{
      const resp = await fetch(`${{API_BASE}}/api/reload-samples`, {{ method: "POST" }});
      const data = await resp.json();
      if (resp.ok) {{
        document.getElementById("statDocs").textContent = data.index_stats.document_count;
        document.getElementById("statChunks").textContent = data.index_stats.chunk_count;
        document.getElementById("statDim").textContent = data.index_stats.dimension;
        const msg = document.getElementById("ingestMsg");
        msg.textContent = "Reloaded sample documents.";
        msg.classList.remove("hidden");
      }}
    }});

    document.getElementById("uploadForm").addEventListener("submit", async (e) => {{
      e.preventDefault();
      const input = document.getElementById("uploadFiles");
      if (!input.files || !input.files.length) return;
      const fd = new FormData();
      for (const f of input.files) fd.append("files", f);
      const resp = await fetch(`${{API_BASE}}/api/ingest`, {{ method: "POST", body: fd }});
      const data = await resp.json();
      const msg = document.getElementById("ingestMsg");
      if (resp.ok) {{
        document.getElementById("statDocs").textContent = data.index_stats.document_count;
        document.getElementById("statChunks").textContent = data.index_stats.chunk_count;
        document.getElementById("statDim").textContent = data.index_stats.dimension;
        msg.textContent = `Indexed ${{data.index_stats.added_chunks}} chunk(s).`;
      }} else {{
        msg.textContent = data.detail || "Upload failed.";
      }}
      msg.classList.remove("hidden");
    }});

    chatForm.addEventListener("submit", async (e) => {{
      e.preventDefault();
      const q = queryInput.value.trim();
      if (!q) return;
      queryInput.value = "";
      sendBtn.disabled = true;

      const userDiv = document.createElement("div");
      userDiv.className = "msg msg-user";
      userDiv.innerHTML = `<div class="msg-role"><span>You</span></div><div class="msg-body">${{esc(q)}}</div>`;
      messagesEl.appendChild(userDiv);

      const botDiv = document.createElement("div");
      botDiv.className = "msg msg-assistant";
      botDiv.innerHTML = `<div class="msg-role"><span class="meta-route">Streaming...</span><span class="meta-lat"></span></div><div class="msg-body"></div><div class="meta-extra"></div>`;
      messagesEl.appendChild(botDiv);
      messagesEl.scrollTop = messagesEl.scrollHeight;

      const bodyEl = botDiv.querySelector(".msg-body");
      const routeEl = botDiv.querySelector(".meta-route");
      const latEl = botDiv.querySelector(".meta-lat");
      const extraEl = botDiv.querySelector(".meta-extra");

      let fullAnswer = "";
      try {{
        const resp = await fetch(`${{API_BASE}}/api/chat-stream`, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            query: q,
            mode: modeSelect.value,
            provider: providerSelect.value,
            model: modelInput.value,
            top_k: Number(topKInput.value || 4),
            chat_history: chatHistory,
          }}),
        }});

        if (!resp.ok) {{
          const err = await resp.json().catch(() => ({{}}));
          throw new Error(err.detail || `Request failed (${{resp.status}})`);
        }}

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let currentEvent = "message";

        while (true) {{
          const {{ value, done }} = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, {{ stream: true }});
          const lines = buffer.split(/\\r?\\n/);
          buffer = lines.pop() || "";

          for (const line of lines) {{
            if (line.startsWith("event: ")) {{
              currentEvent = line.slice(7).trim();
            }} else if (line.startsWith("data: ")) {{
              const raw = line.slice(6);
              const payload = JSON.parse(raw);
              if (currentEvent === "meta") {{
                routeEl.textContent = `${{payload.route}} · ${{payload.provider}}`;
                latEl.textContent = `${{payload.elapsed_ms}} ms`;
                routeBadge.textContent = payload.route;
                let extraHtml = "";
                if (payload.citations && payload.citations.length) {{
                  extraHtml += `<details class="trace"><summary>Source Citations (${{payload.citations.length}})</summary>` +
                    payload.citations.map((c) => `<div class="trace-item">[${{esc(c.source)}}, Page ${{esc(c.page)}} | cosine=${{esc(c.score)}}]\\n${{esc(c.excerpt)}}</div>`).join("") +
                    `</details>`;
                }}
                if (payload.agent_steps && payload.agent_steps.length) {{
                  extraHtml += `<details class="trace"><summary>ReAct Tool Reasoning (${{payload.agent_steps.length}} steps)</summary>` +
                    payload.agent_steps.map((s) => `<div class="trace-item">Step ${{esc(s.step_number)}}: ${{esc(s.action)}}\\nThought: ${{esc(s.thought)}}\\nInput: ${{esc(s.action_input)}}\\nObservation: ${{esc(s.observation)}}</div>`).join("") +
                    `</details>`;
                }}
                extraEl.innerHTML = extraHtml;
              }} else if (currentEvent === "token") {{
                fullAnswer += payload.token || "";
                bodyEl.textContent = fullAnswer;
                messagesEl.scrollTop = messagesEl.scrollHeight;
              }} else if (currentEvent === "error") {{
                throw new Error(payload.detail || "Streaming error");
              }}
            }}
          }}
        }}

        chatHistory.push({{ role: "user", content: q }});
        chatHistory.push({{ role: "assistant", content: fullAnswer }});
      }} catch (err) {{
        routeEl.textContent = "Error";
        bodyEl.textContent = err.message;
      }} finally {{
        sendBtn.disabled = false;
      }}
    }});

    document.getElementById("keysPill").addEventListener("click", () => {{
      document.getElementById("keysPopover").classList.toggle("hidden");
    }});
    document.getElementById("closeKeysBtn").addEventListener("click", () => {{
      document.getElementById("keysPopover").classList.add("hidden");
    }});
    document.getElementById("saveKeysBtn").addEventListener("click", async () => {{
      const resp = await fetch(`${{API_BASE}}/api/config/keys`, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          gemini_api_key: document.getElementById("gemKey").value,
          openai_api_key: document.getElementById("oaiKey").value,
          tavily_api_key: document.getElementById("tavKey").value,
        }}),
      }});
      const data = await resp.json();
      const msg = document.getElementById("keysMsg");
      if (resp.ok) {{
        const st = data.providers_configured;
        document.getElementById("keysDot").classList.toggle("dot-on", Boolean(st.gemini || st.openai));
        msg.textContent = "Keys updated for active session.";
      }} else {{
        msg.textContent = "Failed to update keys.";
      }}
      msg.classList.remove("hidden");
    }});
  </script>
</body>
</html>"""
