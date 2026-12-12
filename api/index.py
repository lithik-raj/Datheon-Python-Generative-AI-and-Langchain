"""Unified FastAPI Portal & Vercel ASGI Entrypoint for Datheon Tasks 1–4."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _load_subapp(module_name: str, task_folder: str) -> FastAPI:
    """Import a Task's FastAPI `app` in isolation without module-name collision on `app.py`."""
    task_dir = ROOT_DIR / task_folder
    task_str = str(task_dir)
    if task_str not in sys.path:
        sys.path.insert(0, task_str)
    app_file = task_dir / "app.py"
    spec = importlib.util.spec_from_file_location(module_name, app_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {app_file}")
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.app


task1_app = _load_subapp("datheon_task1_app", "Task 1")
task2_app = _load_subapp("datheon_task2_app", "Task 2")
task3_app = _load_subapp("datheon_task3_app", "Task 3")

from api.task4_web import app as task4_app  # noqa: E402

portal_app = FastAPI(
    title="Datheon — Python + Generative AI & LangChain Portfolio",
    description="Unified live demo portal serving Tasks 1–4 from one Vercel deployment.",
    version="1.0.0",
    redirect_slashes=False,
)

portal_app.mount("/task1", task1_app)
portal_app.mount("/task2", task2_app)
portal_app.mount("/task3", task3_app)
portal_app.mount("/task4", task4_app)


@portal_app.get("/api/health")
async def portal_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "portal": "Datheon Python + Generative AI & LangChain",
        "tasks": {
            "task1": "/task1/",
            "task2": "/task2/",
            "task3": "/task3/",
            "task4": "/task4/",
        },
    }


PORTAL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Datheon — Python + Generative AI &amp; LangChain Live Portal</title>
  <style>
    :root {
      --bg: #ffffff;
      --surface: #f8fafc;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --blue: #2563eb;
      --green: #16a34a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }
    .container {
      max-width: 1120px;
      margin: 0 auto;
      padding: 40px 24px 72px;
    }
    .hero {
      border-bottom: 1px solid var(--border);
      padding-bottom: 28px;
      margin-bottom: 32px;
    }
    .eyebrow {
      display: inline-block;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--blue);
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 12px;
    }
    h1 {
      margin: 0 0 10px;
      font-size: 32px;
      letter-spacing: -0.025em;
    }
    .subtitle {
      margin: 0;
      color: var(--muted);
      max-width: 760px;
      font-size: 15px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 20px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .card:hover {
      border-color: #94a3b8;
      transform: translateY(-2px);
    }
    .task-num {
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .card h2 {
      margin: 0 0 10px;
      font-size: 19px;
      letter-spacing: -0.015em;
    }
    .card p {
      margin: 0 0 16px;
      font-size: 14px;
      color: var(--muted);
    }
    .tags {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 18px;
    }
    .tag {
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 6px;
      background: #ffffff;
      border: 1px solid var(--border);
      color: var(--text);
    }
    .launch {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 100%;
      padding: 10px 14px;
      border-radius: 9px;
      background: #0f172a;
      color: #ffffff;
      font-size: 13px;
      font-weight: 600;
      text-decoration: none;
    }
    .launch:hover { background: #1e293b; }
    .footer-note {
      margin-top: 32px;
      padding: 16px 18px;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: #ffffff;
      font-size: 13px;
      color: var(--muted);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-weight: 600;
      color: var(--text);
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--green);
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <span class="eyebrow">Datheon Internship · Live Demo Hub</span>
      <h1>Python + Generative AI &amp; LangChain</h1>
      <p class="subtitle">
        All four internship tasks deployed together from a single repository. Every task includes a zero-key
        <strong>Local / Offline</strong> engine out-of-the-box plus optional <strong>Google Gemini</strong> and
        <strong>OpenAI</strong> integration via each workbench's API Keys panel.
      </p>
    </header>

    <main class="grid">
      <article class="card">
        <div>
          <div class="task-num">Task 01</div>
          <h2>Structured Prompt Pipeline &amp; JSON Extractor</h2>
          <p>Parameterized few-shot prompt templates with strict Pydantic v2 schema validation and error-guided repair for invoices and resumes.</p>
          <div class="tags">
            <span class="tag">FastAPI</span>
            <span class="tag">Pydantic v2</span>
            <span class="tag">Few-Shot Prompts</span>
          </div>
        </div>
        <a class="launch" href="/task1/">Open Task 1 Live Demo →</a>
      </article>

      <article class="card">
        <div>
          <div class="task-num">Task 02</div>
          <h2>Customer Document Q&amp;A RAG Assistant</h2>
          <p>LangChain RecursiveCharacterTextSplitter + FAISS dense vector index answering customer questions strictly with page citations.</p>
          <div class="tags">
            <span class="tag">LangChain</span>
            <span class="tag">FAISS</span>
            <span class="tag">Page Citations</span>
          </div>
        </div>
        <a class="launch" href="/task2/">Open Task 2 Live Demo →</a>
      </article>

      <article class="card">
        <div>
          <div class="task-num">Task 03</div>
          <h2>Multi-Tool Autonomous ReAct Agent</h2>
          <p>Autonomous reasoning loop (Thought → Action → Observation) with Web Search, AST Python Calculator, and Workspace File Reader.</p>
          <div class="tags">
            <span class="tag">LangChain @tool</span>
            <span class="tag">ReAct Loop</span>
            <span class="tag">DuckDuckGo / Tavily</span>
          </div>
        </div>
        <a class="launch" href="/task3/">Open Task 3 Live Demo →</a>
      </article>

      <article class="card">
        <div>
          <div class="task-num">Task 04</div>
          <h2>Streaming Conversational RAG &amp; Agent</h2>
          <p>Live SSE token-streaming web UI backed by Task 4's LangChain FAISS RAG &amp; ReAct orchestrator (Streamlit app preserved in <code>Task 4/app.py</code>).</p>
          <div class="tags">
            <span class="tag">SSE Streaming</span>
            <span class="tag">Hybrid RAG + Agent</span>
            <span class="tag">Streamlit + FastAPI</span>
          </div>
        </div>
        <a class="launch" href="/task4/">Open Task 4 Live Demo →</a>
      </article>
    </main>

    <footer class="footer-note">
      <span class="status-pill"><span class="dot"></span> 4 / 4 Tasks Active in Unified Deployment</span>
      <span>Repository: <code>Datheon-Python-Generative-AI-and-Langchain</code></span>
    </footer>
  </div>
</body>
</html>
"""


@portal_app.get("/", response_class=HTMLResponse)
async def root_portal() -> HTMLResponse:
    return HTMLResponse(PORTAL_HTML)


class VercelPathNormalizer:
    """Normalize `/api/index` prefix if Vercel rewrite passes it into ASGI scope."""

    def __init__(self, inner_app: Any) -> None:
        self.inner_app = inner_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") in {"http", "websocket"}:
            path = scope.get("path", "/")
            if path == "/api/index":
                scope = dict(scope, path="/", root_path="")
            elif path.startswith("/api/index/"):
                scope = dict(scope, path=path[len("/api/index") :], root_path="")
        await self.inner_app(scope, receive, send)


app = VercelPathNormalizer(portal_app)
