"""Multi-Tool Autonomous ReAct Agent Executor (Thought -> Action -> Observation -> Final Answer)."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from dotenv import load_dotenv

from tools import AGENT_TOOLS, TOOLS_BY_NAME, get_tool_specs, list_workspace_files

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "local": "autonomous-react-planner-v1",
}

_PLACEHOLDER_PREFIXES = ("your_", "replace_with", "changeme")


class AgentError(RuntimeError):
    """Base error raised by the autonomous agent."""


class MissingAPIKeyError(AgentError):
    """Raised when an LLM provider mode is selected without an API key."""


@dataclass
class AgentStep:
    """One autonomous reasoning + tool execution step."""

    step_number: int
    thought: str
    action: str
    action_input: str
    observation: str


@dataclass
class AgentRunResult:
    """Complete execution trace and final answer produced by the agent."""

    query: str
    provider: str
    model: str
    steps: list[AgentStep] = field(default_factory=list)
    final_answer: str = ""
    tools_used: list[str] = field(default_factory=list)
    elapsed_ms: int = 0


def _is_configured_secret(value: Optional[str]) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    return not cleaned.lower().startswith(_PLACEHOLDER_PREFIXES)


def get_provider_status() -> dict[str, bool]:
    return {
        "gemini": _is_configured_secret(os.getenv("GEMINI_API_KEY"))
        or _is_configured_secret(os.getenv("GOOGLE_API_KEY")),
        "openai": _is_configured_secret(os.getenv("OPENAI_API_KEY")),
        "tavily": _is_configured_secret(os.getenv("TAVILY_API_KEY")),
        "local": True,
    }


def save_env_keys(
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    tavily_api_key: Optional[str] = None,
) -> dict[str, bool]:
    """Persist API keys into Task 3/.env and reload environment."""
    existing: dict[str, str] = {}
    if ENV_FILE_PATH.exists():
        for raw_line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            existing[k.strip()] = v.strip()

    def _apply(env_name: str, val: Optional[str]) -> None:
        if val is None:
            return
        cleaned = val.replace("\r", "").replace("\n", "").strip()
        if cleaned:
            existing[env_name] = cleaned
            os.environ[env_name] = cleaned
        else:
            existing.pop(env_name, None)
            os.environ.pop(env_name, None)

    _apply("GEMINI_API_KEY", gemini_api_key)
    _apply("OPENAI_API_KEY", openai_api_key)
    _apply("TAVILY_API_KEY", tavily_api_key)

    lines = [
        "# API keys for Task 3 Multi-Tool Autonomous AI Agent",
        f"GEMINI_API_KEY={existing.get('GEMINI_API_KEY', '')}",
        f"OPENAI_API_KEY={existing.get('OPENAI_API_KEY', '')}",
        f"TAVILY_API_KEY={existing.get('TAVILY_API_KEY', '')}",
    ]
    try:
        ENV_FILE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    except OSError:
        pass
    return get_provider_status()


def _resolve_key(provider: str, explicit_key: Optional[str] = None) -> str:
    candidates = (
        (explicit_key, os.getenv("GEMINI_API_KEY"), os.getenv("GOOGLE_API_KEY"))
        if provider == "gemini"
        else (explicit_key, os.getenv("OPENAI_API_KEY"))
    )
    for c in candidates:
        if _is_configured_secret(c):
            return (c or "").strip()
    env_var = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    raise MissingAPIKeyError(
        f"{provider.title()} API key not found. Save {env_var} via the floating API Keys dock "
        "or switch Mode to 'Autonomous ReAct Planner (Offline + Live DuckDuckGo)'."
    )


def _call_gemini_step(prompt: str, model_name: str, api_key: Optional[str]) -> str:
    key = _resolve_key("gemini", api_key)
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=genai.GenerationConfig(temperature=0.1, stop_sequences=["Observation:"]),
        )
        resp = model.generate_content(prompt)
        text = getattr(resp, "text", None)
    except ImportError:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "stopSequences": ["Observation:"]},
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, params={"key": key}, json=payload)
            if resp.status_code >= 400:
                raise AgentError(f"Gemini API error ({resp.status_code}): {resp.text}")
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content", {}).get("parts") or []) if candidates else []
            text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise AgentError("Gemini returned an empty reasoning step.")
    return text.strip()


def _call_openai_step(prompt: str, model_name: str, api_key: Optional[str]) -> str:
    key = _resolve_key("openai", api_key)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "stop": ["Observation:"],
        "messages": [{"role": "user", "content": prompt}],
    }
    with httpx.Client(timeout=60.0) as client:
        resp = client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
        if resp.status_code >= 400:
            raise AgentError(f"OpenAI API error ({resp.status_code}): {resp.text}")
        return resp.json()["choices"][0]["message"]["content"].strip()


REACT_SYSTEM_PROMPT = """You are an autonomous multi-tool research AI agent.
You have access to the following LangChain tools:

{tool_descriptions}

Always follow this EXACT format on each step:
Thought: <your concise reasoning about what to do next>
Action: <one of: {tool_names}>
Action Input: <single string argument for the chosen tool>

After you receive an Observation, continue with another Thought/Action/Action Input OR conclude with:
Thought: I now have all observations needed to answer the query completely.
Final Answer: <clear, well-structured final response citing observed numbers, files, and search sources>

Begin!

User Query: {query}
{scratchpad}"""


def _parse_react_output(raw_text: str) -> tuple[str, Optional[str], Optional[str], Optional[str]]:
    """Parse Thought, Action, Action Input, or Final Answer from an LLM ReAct response."""
    thought_m = re.search(r"Thought:\s*(.*?)(?=\n(?:Action:|Final Answer:)|$)", raw_text, re.DOTALL | re.I)
    thought = thought_m.group(1).strip() if thought_m else raw_text.strip()

    final_m = re.search(r"Final Answer:\s*(.*)$", raw_text, re.DOTALL | re.I)
    if final_m:
        return thought, None, None, final_m.group(1).strip()

    action_m = re.search(r"Action:\s*([a-zA-Z0-9_]+)", raw_text, re.I)
    input_m = re.search(r"Action Input:\s*(.*?)(?=\nObservation:|$)", raw_text, re.DOTALL | re.I)
    if action_m:
        action_name = action_m.group(1).strip()
        action_input = input_m.group(1).strip().strip('"').strip("'") if input_m else ""
        return thought, action_name, action_input, None

    return thought, None, None, raw_text.strip()


def _extract_math_expressions(query: str) -> list[str]:
    """Identify arithmetic expressions or structured numeric formulas in a compound query."""
    # Direct expression patterns like (48000 - 31250) / 48000 * 100 or sqrt(144) + 25*4
    candidates: list[str] = []
    explicit_patterns = re.findall(
        r"(?:calculate|compute|evaluate|solve)?[:\s]*([\(\)\d\.\s\+\-\*/\^%]+|(?:sqrt|log|log10|pow|round|abs|sin|cos|sum|min|max)\([^\)]+\)(?:\s*[\+\-\*/]\s*[\d\.\(\)]+)*)",
        query,
        re.I,
    )
    for item in explicit_patterns:
        cand = item.strip().replace("^", "**")
        if any(op in cand for op in ("+", "-", "*", "/", "sqrt(", "log(", "pow(")) and re.search(r"\d", cand):
            if len(cand) >= 3:
                candidates.append(cand)
    return candidates


def _build_calc_from_observations(query: str, file_observations: dict[str, str]) -> list[tuple[str, str]]:
    """Derive exact Python calculator expressions from read local files + query intent."""
    tasks: list[tuple[str, str]] = []
    q_low = query.lower()

    if "project_budget.json" in file_observations:
        try:
            budget = json.loads(file_observations["project_budget.json"])
            approved = budget.get("approved_budget_usd")
            spent = budget.get("spent_to_date_usd")
            reserve = budget.get("contingency_reserve_usd", 0)
            if approved and spent is not None:
                if "remaining" in q_low or "percent" in q_low or "budget" in q_low:
                    tasks.append(
                        (
                            f"Compute remaining budget and percentage left from {budget['project']}",
                            f"round(({approved} - {spent}) / {approved} * 100, 2)",
                        )
                    )
                    if "reserve" in q_low or "contingency" in q_low:
                        tasks.append(
                            (
                                "Compute net remaining budget after contingency reserve",
                                f"{approved} - {spent} - {reserve}",
                            )
                        )
        except Exception:
            pass

    if "q4_sales_report.csv" in file_observations:
        try:
            reader = csv.DictReader(io.StringIO(file_observations["q4_sales_report.csv"]))
            terms = []
            for row in reader:
                units = float(row["units_sold"])
                price = float(row["unit_price_usd"])
                disc = float(row["discount_pct"])
                terms.append(f"({units} * {price} * (1 - {disc}/100))")
            if terms:
                tasks.append(
                    (
                        "Calculate total net Q4 revenue across all regions after discounts",
                        "round(" + " + ".join(terms) + ", 2)",
                    )
                )
        except Exception:
            pass

    if "vendor_pricing_notes.txt" in file_observations:
        text = file_observations["vendor_pricing_notes.txt"]
        seat_m = re.search(r"\$(\d+(?:\.\d+)?)\s+per\s+seat\s+per\s+month", text, re.I)
        disc_m = re.search(r"(\d+(?:\.\d+)?)%\s+off", text, re.I)
        head_m = re.search(r"(\d+)\s+engineers", text, re.I)
        if seat_m and head_m:
            rate = float(seat_m.group(1))
            seats = int(head_m.group(1))
            disc = float(disc_m.group(1)) if disc_m else 0.0
            tasks.append(
                (
                    f"Compute discounted annual gateway cost for {seats} seats at ${rate}/mo with {disc}% discount",
                    f"round({seats} * {rate} * 12 * (1 - {disc}/100), 2)",
                )
            )

    return tasks


def _extract_web_query(query: str) -> Optional[str]:
    q_low = query.lower()
    search_triggers = (
        "search",
        "duckduckgo",
        "look up",
        "lookup",
        "web",
        "online",
        "latest",
        "current",
        "documentation",
        "docs",
        "release",
        "news",
        "who is",
        "what is the current",
    )
    if not any(t in q_low for t in search_triggers):
        return None

    m = re.search(
        r"(?:search(?:\s+duckduckgo)?\s+for|look\s*up(?:\s+on\s+duckduckgo)?|find\s+online\s+about)\s+(.+?)(?:\.|$)",
        query,
        re.I,
    )
    if m:
        return m.group(1).strip()

    # Fallback: strip file names & math instructions to form clean web query
    cleaned = re.sub(r"\b[\w\-]+\.(?:csv|json|txt|md|pdf)\b", "", query, flags=re.I)
    cleaned = re.sub(r"\b(?:read|calculate|compute|using the python calculator|and)\b", " ", cleaned, flags=re.I)
    cleaned = " ".join(cleaned.split()).strip(" .,?")
    return cleaned if len(cleaned) >= 4 else query.strip()


class MultiToolAgent:
    """LangChain Multi-Tool Autonomous AI Agent with Thought -> Action -> Observation -> Final Answer loop."""

    def __init__(
        self,
        provider: str = "local",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_steps: int = 6,
        llm_step_callable: Optional[Callable[[str, str, Optional[str]], str]] = None,
    ) -> None:
        normalized = provider.strip().lower()
        if llm_step_callable is None and normalized not in {"gemini", "openai", "local"}:
            raise ValueError(f"Unsupported provider '{provider}'. Choose 'local', 'gemini', or 'openai'.")
        self.provider = normalized
        self.model = (model or "").strip() or DEFAULT_MODELS[normalized]
        self.api_key = api_key
        self.max_steps = max(1, min(max_steps, 10))
        self._llm_step_callable = llm_step_callable

    def _invoke_tool(self, tool_name: str, tool_input: str) -> str:
        tool_obj = TOOLS_BY_NAME.get(tool_name)
        if tool_obj is None:
            return json.dumps(
                {"error": f"Unknown tool '{tool_name}'. Available tools: {list(TOOLS_BY_NAME.keys())}"}
            )
        return str(tool_obj.invoke(tool_input))

    def _run_offline_react(self, query: str) -> AgentRunResult:
        """Autonomous ReAct planner that inspects query sub-goals and executes LangChain tools step by step."""
        started = time.perf_counter()
        steps: list[AgentStep] = []
        tools_used: list[str] = []
        file_contents: dict[str, str] = {}
        calc_results: list[dict[str, Any]] = []
        web_results: Optional[dict[str, Any]] = None

        available_names = [f["name"] for f in list_workspace_files()]
        step_num = 0

        # 1. Identify any workspace files mentioned in the query (or requested via 'read file' / 'list files')
        mentioned_files = [name for name in available_names if name.lower() in query.lower()]
        if not mentioned_files and re.search(r"\b(local\s+file|workspace\s+files|read\s+files|list\s+files)\b", query, re.I):
            step_num += 1
            obs = self._invoke_tool("local_file_reader", "LIST")
            tools_used.append("local_file_reader")
            steps.append(
                AgentStep(
                    step_number=step_num,
                    thought="The user asked about local workspace files. Let me list available files first.",
                    action="local_file_reader",
                    action_input="LIST",
                    observation=obs,
                )
            )

        for fname in mentioned_files:
            if step_num >= self.max_steps:
                break
            step_num += 1
            obs = self._invoke_tool("local_file_reader", fname)
            tools_used.append("local_file_reader")
            steps.append(
                AgentStep(
                    step_number=step_num,
                    thought=f"The query references '{fname}'. I should read its contents using local_file_reader.",
                    action="local_file_reader",
                    action_input=fname,
                    observation=obs,
                )
            )
            try:
                parsed = json.loads(obs)
                if "content" in parsed:
                    file_contents[fname] = parsed["content"]
            except Exception:
                pass

        # 2. Identify calculations derived from read files or explicit math expressions
        calc_tasks = _build_calc_from_observations(query, file_contents)
        for expr in _extract_math_expressions(query):
            calc_tasks.append((f"Evaluate mathematical expression '{expr}'", expr))

        for reason, expr in calc_tasks:
            if step_num >= self.max_steps:
                break
            step_num += 1
            obs = self._invoke_tool("python_calculator", expr)
            tools_used.append("python_calculator")
            steps.append(
                AgentStep(
                    step_number=step_num,
                    thought=f"{reason} using python_calculator for exact arithmetic.",
                    action="python_calculator",
                    action_input=expr,
                    observation=obs,
                )
            )
            try:
                calc_results.append(json.loads(obs))
            except Exception:
                pass

        # 3. Identify real-time web search component
        web_q = _extract_web_query(query)
        if web_q and step_num < self.max_steps:
            step_num += 1
            obs = self._invoke_tool("web_search", web_q)
            tools_used.append("web_search")
            steps.append(
                AgentStep(
                    step_number=step_num,
                    thought=f"I need real-time web information for '{web_q}'. Let me invoke web_search.",
                    action="web_search",
                    action_input=web_q,
                    observation=obs,
                )
            )
            try:
                web_results = json.loads(obs)
            except Exception:
                pass

        # If no specific trigger matched, default to live web_search
        if not steps:
            step_num = 1
            obs = self._invoke_tool("web_search", query)
            tools_used.append("web_search")
            steps.append(
                AgentStep(
                    step_number=1,
                    thought="No local file or explicit math expression was detected; searching the web for current information.",
                    action="web_search",
                    action_input=query,
                    observation=obs,
                )
            )
            try:
                web_results = json.loads(obs)
            except Exception:
                pass

        # Synthesize crisp Final Answer strictly from Observations
        answer_parts: list[str] = []
        if file_contents:
            answer_parts.append(
                "Local Files Read: " + ", ".join(file_contents.keys()) + "."
            )
        for cr in calc_results:
            if "formatted" in cr:
                answer_parts.append(f"Calculation `{cr['expression']}` = {cr['formatted']}.")
        if web_results:
            items = web_results.get("results", [])
            if items:
                top_lines = [f"- {it.get('title')} ({it.get('url')}): {it.get('snippet')}" for it in items[:3]]
                answer_parts.append(
                    f"Live {web_results.get('engine', 'web').title()} Search Results for '{web_results.get('query')}':\n"
                    + "\n".join(top_lines)
                )
            elif web_results.get("error"):
                answer_parts.append(f"Web search encountered an error: {web_results['error']}")
            else:
                answer_parts.append(f"Live search for '{web_results.get('query')}' returned 0 results.")

        final_answer = "\n\n".join(answer_parts) if answer_parts else "Completed tool execution."
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return AgentRunResult(
            query=query,
            provider=self.provider,
            model=self.model,
            steps=steps,
            final_answer=final_answer,
            tools_used=list(dict.fromkeys(tools_used)),
            elapsed_ms=elapsed_ms,
        )

    def run(self, query: str) -> AgentRunResult:
        """Execute the autonomous Thought -> Action -> Observation -> Final Answer loop."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise AgentError("Please enter a query for the autonomous agent.")

        if self.provider == "local" and self._llm_step_callable is None:
            return self._run_offline_react(cleaned_query)

        started = time.perf_counter()
        tool_specs = get_tool_specs()
        tool_desc = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_specs)
        tool_names = ", ".join(t["name"] for t in tool_specs)

        scratchpad = ""
        steps: list[AgentStep] = []
        tools_used: list[str] = []
        final_answer = ""

        step_fn = self._llm_step_callable or (
            _call_gemini_step if self.provider == "gemini" else _call_openai_step
        )

        for step_num in range(1, self.max_steps + 1):
            prompt = REACT_SYSTEM_PROMPT.format(
                tool_descriptions=tool_desc,
                tool_names=tool_names,
                query=cleaned_query,
                scratchpad=scratchpad,
            )
            raw_reply = step_fn(prompt, self.model, self.api_key)
            thought, action, action_input, maybe_final = _parse_react_output(raw_reply)

            if maybe_final is not None:
                final_answer = maybe_final
                break

            if not action:
                final_answer = raw_reply
                break

            observation = self._invoke_tool(action, action_input or "")
            tools_used.append(action)
            steps.append(
                AgentStep(
                    step_number=step_num,
                    thought=thought,
                    action=action,
                    action_input=action_input or "",
                    observation=observation,
                )
            )
            scratchpad += (
                f"\nThought: {thought}\n"
                f"Action: {action}\n"
                f"Action Input: {action_input or ''}\n"
                f"Observation: {observation}\n"
            )

        if not final_answer:
            final_answer = (
                "Reached maximum reasoning steps. Latest observation:\n"
                + (steps[-1].observation if steps else "No observations recorded.")
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return AgentRunResult(
            query=cleaned_query,
            provider=self.provider,
            model=self.model,
            steps=steps,
            final_answer=final_answer,
            tools_used=list(dict.fromkeys(tools_used)),
            elapsed_ms=elapsed_ms,
        )


def format_reasoning_trace(result: AgentRunResult) -> str:
    """Format an AgentRunResult as a readable console reasoning chain."""
    lines = [
        f"Query: {result.query}",
        f"Mode: {result.provider} ({result.model}) | Elapsed: {result.elapsed_ms} ms",
        "=" * 72,
    ]
    for s in result.steps:
        lines.extend(
            [
                f"[Step {s.step_number}]",
                f"Thought: {s.thought}",
                f"Action: {s.action}",
                f"Action Input: {s.action_input}",
                f"Observation: {s.observation}",
                "-" * 72,
            ]
        )
    lines.append(f"Final Answer:\n{result.final_answer}")
    return "\n".join(lines)
