# Task 3: Multi-Tool Autonomous AI Agent

A LangChain multi-tool autonomous ReAct AI agent equipped with:
1. **`web_search`** — Real-time web search via DuckDuckGo (or Tavily when `TAVILY_API_KEY` is configured).
2. **`python_calculator`** — Safe AST-evaluated Python arithmetic & math calculator (`+`, `-`, `*`, `/`, `**`, `sqrt`, `log`, `round`, `sum`, etc.).
3. **`local_file_reader`** — Sandboxed reader for `.csv`, `.json`, `.txt`, `.md`, and `.pdf` files inside `workspace_files/`.

Displays the full autonomous reasoning loop: **Thought → Action → Action Input → Observation → Final Answer**.

## Quick Start

1. Run the Console AI Agent:
   ```powershell
   python agent_cli.py --query "Read project_budget.json, calculate the remaining budget percentage using the Python calculator, and search DuckDuckGo for LangChain official documentation."
   ```

2. Run the Web Workbench:
   ```powershell
   python app.py
   ```
   Open `http://127.0.0.1:8003`.

3. Run Automated Tests:
   ```powershell
   python -m unittest discover -s tests -v
   ```
