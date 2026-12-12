"""LangChain @tool definitions for Real-Time Web Search, Safe Python Math Calculator, and Local File Reader."""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from langchain_core.tools import tool
from lxml import html as lxml_html
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR / "workspace_files"
TMP_WORKSPACE_DIR = Path(tempfile.gettempdir()) / "task3_workspace_files"
try:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass


# ---------------------------------------------------------------------------
# 1. Safe AST-based Python Math Calculator
# ---------------------------------------------------------------------------
_ALLOWED_BINOPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.AST], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}

_ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.List):
        return [_eval_ast_node(el) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_node(el) for el in node.elts)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_eval_ast_node(a) for a in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported or unsafe expression element: {ast.dump(node)}")


def evaluate_math_expression(expression: str) -> str:
    """Safely evaluate a Python arithmetic/math expression without exec/eval."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Empty math expression.")
    # Allow caret ^ as exponent if someone passes it? Keep standard **; normalize commas in numbers if harmless
    tree = ast.parse(cleaned, mode="eval")
    result = _eval_ast_node(tree)
    if isinstance(result, float):
        result_str = f"{result:.6f}".rstrip("0").rstrip(".") if not result.is_integer() else str(int(result))
    else:
        result_str = str(result)
    return json.dumps({"expression": cleaned, "result": result, "formatted": result_str})


@tool("python_calculator")
def python_calculator_tool(expression: str) -> str:
    """Evaluate mathematical expressions in Python (supports +, -, *, /, **, %, sqrt, log, round, sum, min, max, pi, e)."""
    try:
        return evaluate_math_expression(expression)
    except Exception as exc:
        return json.dumps({"expression": expression, "error": str(exc)})


# ---------------------------------------------------------------------------
# 2. Local File Reader (Sandboxed to Task 3/workspace_files)
# ---------------------------------------------------------------------------
def list_workspace_files() -> list[dict[str, Any]]:
    """List available files inside Task 3/workspace_files (and serverless /tmp uploads if any)."""
    seen: dict[str, dict[str, Any]] = {}
    for directory in (WORKSPACE_DIR, TMP_WORKSPACE_DIR):
        if not directory.exists():
            continue
        for p in sorted(directory.iterdir()):
            if p.is_file():
                seen[p.name] = {"name": p.name, "size_bytes": p.stat().st_size}
    return [seen[k] for k in sorted(seen)]


def save_workspace_file(filename: str, content: bytes) -> str:
    """Save a file into workspace_files, falling back to /tmp on read-only filesystems."""
    safe_name = Path(filename).name
    if not safe_name:
        raise ValueError("Invalid filename.")
    for directory in (WORKSPACE_DIR, TMP_WORKSPACE_DIR):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            target = (directory / safe_name).resolve()
            if target.parent != directory.resolve():
                raise ValueError("Invalid filename.")
            target.write_bytes(content)
            return safe_name
        except OSError:
            continue
    raise OSError("Unable to write workspace file.")


def read_workspace_file(filename: str) -> str:
    """Read a local file safely from Task 3/workspace_files."""
    candidate_name = Path(filename.strip()).name
    if not candidate_name:
        raise ValueError("Filename cannot be empty.")
    target: Path | None = None
    for directory in (TMP_WORKSPACE_DIR, WORKSPACE_DIR):
        if not directory.exists():
            continue
        candidate = (directory / candidate_name).resolve()
        if candidate.parent != directory.resolve():
            raise PermissionError("Access restricted to workspace_files directory.")
        if candidate.exists():
            target = candidate
            break
    if target is None:
        available = [f["name"] for f in list_workspace_files()]
        raise FileNotFoundError(
            f"File '{candidate_name}' not found in workspace_files. Available files: {available}"
        )

    if target.suffix.lower() == ".pdf":
        reader = PdfReader(str(target))
        content = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    else:
        content = target.read_text(encoding="utf-8", errors="replace").strip()

    return json.dumps(
        {
            "filename": target.name,
            "size_bytes": target.stat().st_size,
            "content": content,
        },
        indent=2,
    )


@tool("local_file_reader")
def local_file_reader_tool(filename: str) -> str:
    """Read the contents of a local file from workspace_files (e.g., 'q4_sales_report.csv', 'project_budget.json', 'vendor_pricing_notes.txt'). Pass 'LIST' to see available files."""
    try:
        if filename.strip().upper() in {"LIST", "*", "."}:
            return json.dumps({"available_files": list_workspace_files()}, indent=2)
        return read_workspace_file(filename)
    except Exception as exc:
        return json.dumps({"filename": filename, "error": str(exc)})


# ---------------------------------------------------------------------------
# 3. Real-Time Web Search (Tavily if configured, else DuckDuckGo HTML + Instant Answer)
# ---------------------------------------------------------------------------
def _clean_ddg_href(href: str) -> str:
    if "uddg=" in href:
        parsed = urlparse(href)
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


def run_realtime_web_search(query: str, max_results: int = 4) -> str:
    """Execute a live web search via Tavily (if TAVILY_API_KEY is set) or DuckDuckGo."""
    cleaned_q = query.strip()
    if not cleaned_q:
        return json.dumps({"error": "Search query cannot be empty."})

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key and not tavily_key.lower().startswith("your_"):
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(
                    "https://api.tavily.com/search",
                    json={"api_key": tavily_key, "query": cleaned_q, "max_results": max_results},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    results = [
                        {
                            "title": item.get("title", ""),
                            "url": item.get("url", ""),
                            "snippet": item.get("content", ""),
                        }
                        for item in data.get("results", [])[:max_results]
                    ]
                    if results:
                        return json.dumps({"engine": "tavily", "query": cleaned_q, "results": results}, indent=2)
        except Exception:
            pass

    results: list[dict[str, str]] = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    }

    # Try DuckDuckGo HTML search endpoint first for rich live web results
    try:
        with httpx.Client(timeout=12.0, follow_redirects=True, headers=headers) as client:
            resp = client.get("https://html.duckduckgo.com/html/", params={"q": cleaned_q})
            if resp.status_code == 200 and resp.text:
                doc = lxml_html.fromstring(resp.text)
                nodes = doc.xpath("//div[contains(@class, 'result__body')]")
                for node in nodes[:max_results]:
                    title_el = node.xpath(".//a[contains(@class, 'result__a')]")
                    snip_el = node.xpath(".//a[contains(@class, 'result__snippet')] | .//div[contains(@class, 'result__snippet')]")
                    if title_el:
                        title = " ".join(title_el[0].text_content().split())
                        href = _clean_ddg_href(title_el[0].get("href", ""))
                        snippet = " ".join(snip_el[0].text_content().split()) if snip_el else ""
                        results.append({"title": title, "url": href, "snippet": snippet})
    except Exception:
        pass

    # Fallback / supplement with DuckDuckGo Instant Answer JSON API
    if not results:
        try:
            with httpx.Client(timeout=10.0, headers=headers) as client:
                ia_resp = client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": cleaned_q, "format": "json", "no_html": "1", "skip_disambig": "1"},
                )
                if ia_resp.status_code == 200:
                    ia = ia_resp.json()
                    if ia.get("AbstractText"):
                        results.append(
                            {
                                "title": ia.get("Heading") or cleaned_q,
                                "url": ia.get("AbstractURL") or "https://duckduckgo.com",
                                "snippet": ia["AbstractText"],
                            }
                        )
                    for topic in ia.get("RelatedTopics", []):
                        if len(results) >= max_results:
                            break
                        if isinstance(topic, dict) and topic.get("Text"):
                            results.append(
                                {
                                    "title": topic.get("Text", "")[:80],
                                    "url": topic.get("FirstURL", "https://duckduckgo.com"),
                                    "snippet": topic.get("Text", ""),
                                }
                            )
        except Exception as exc:
            return json.dumps({"engine": "duckduckgo", "query": cleaned_q, "error": str(exc), "results": []})

    return json.dumps(
        {
            "engine": "duckduckgo",
            "query": cleaned_q,
            "results": results,
        },
        indent=2,
    )


@tool("web_search")
def web_search_tool(query: str) -> str:
    """Search the web in real time using DuckDuckGo (or Tavily if TAVILY_API_KEY is set) for current facts, documentation, or news."""
    return run_realtime_web_search(query, max_results=4)


AGENT_TOOLS = [web_search_tool, python_calculator_tool, local_file_reader_tool]
TOOLS_BY_NAME = {t.name: t for t in AGENT_TOOLS}


def get_tool_specs() -> list[dict[str, Any]]:
    """Return metadata for the registered LangChain tools for UI inspection and LLM prompt binding."""
    return [
        {
            "name": t.name,
            "description": t.description,
            "args_schema": t.args_schema.model_json_schema() if t.args_schema else {},
        }
        for t in AGENT_TOOLS
    ]
