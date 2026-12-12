# Datheon — Python + Generative AI & LangChain Portfolio

Unified repository containing all **4 Datheon Python + Generative AI & LangChain tasks**, plus a **Vercel-ready FastAPI Portal (`api/index.py`)** serving all 4 tasks live from one deployment.

## Live Portal & Tasks Overview

| Route | Task | Stack & Capabilities |
| :--- | :--- | :--- |
| `/` | **Unified Portal** | Interactive launcher for Tasks 1–4 with live status checks |
| `/task1/` | **Task 1 — Structured LLM Prompt Pipeline & JSON Extractor** | FastAPI + Pydantic v2 strict schema validation, parameterized few-shot prompts, error-guided repair loop, invoice & resume extraction (`Local` / `Gemini` / `OpenAI`) |
| `/task2/` | **Task 2 — Customer Document Q&A RAG Assistant** | FastAPI + LangChain `RecursiveCharacterTextSplitter` + FAISS dense vector store with `[Source: <file>, Page <page>]` citations |
| `/task3/` | **Task 3 — Multi-Tool Autonomous ReAct AI Agent** | FastAPI + LangChain `@tool` agent with Web Search (DuckDuckGo / Tavily), Safe AST Python Calculator, and Sandboxed Workspace File Reader |
| `/task4/` | **Task 4 — Conversational Streaming RAG & ReAct Agent** | Original **Streamlit** app (`Task 4/app.py`) + **Vercel FastAPI SSE Web Adapter** (`api/task4_web.py`) sharing `rag_engine.py` and `agent_engine.py` |

---

## Repository Structure

```text
.
├── api/
│   ├── index.py          # Unified FastAPI portal & Vercel ASGI entrypoint
│   └── task4_web.py      # FastAPI SSE streaming web adapter for Task 4
├── Task 1/               # Structured Prompt Pipeline & JSON Extractor (FastAPI + CLI)
├── Task 2/               # Customer Document Q&A RAG + FAISS (FastAPI + CLI)
├── Task 3/               # Multi-Tool Autonomous ReAct Agent (FastAPI + CLI)
├── Task 4/               # Conversational Streaming RAG & Agent (Streamlit + LangChain)
├── requirements.txt      # Vercel serverless dependencies
└── vercel.json           # Unified routing config
```

---

## Running Locally

### 1. Unified Web Portal (All 4 Tasks on 1 Server)
```bash
pip install -r requirements.txt
uvicorn api.index:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000`.

### 2. Running Individual Tasks Standalone
- **Task 1:** `cd "Task 1" && python app.py` (`http://127.0.0.1:8000`)
- **Task 2:** `cd "Task 2" && python app.py` (`http://127.0.0.1:8002`)
- **Task 3:** `cd "Task 3" && python app.py` (`http://127.0.0.1:8003`)
- **Task 4 (Streamlit):** `cd "Task 4" && pip install -r requirements.txt && streamlit run app.py` (`http://localhost:8501`)

### 3. Automated Tests
```bash
python -m unittest discover -s "Task 1/tests" -v
python -m unittest discover -s "Task 2/tests" -v
python -m unittest discover -s "Task 3/tests" -v
python -m unittest discover -s "Task 4/tests" -v
```

> **Note on Environment Keys:** All 4 tasks run out-of-the-box in **Local / Offline mode** without paid API keys. Optional `GEMINI_API_KEY`, `OPENAI_API_KEY`, and `TAVILY_API_KEY` values can be configured via `.env` (see each task's `.env.example`) or inside the web UI's API Keys panel.
