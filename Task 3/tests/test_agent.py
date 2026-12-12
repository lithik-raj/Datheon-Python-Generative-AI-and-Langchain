"""Automated tests for Task 3 Multi-Tool Autonomous AI Agent."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

TASK3_DIR = Path(__file__).resolve().parent.parent
if str(TASK3_DIR) not in sys.path:
    sys.path.insert(0, str(TASK3_DIR))

import agent as agent_mod
import agent_cli
import tools as tools_mod
from agent import MultiToolAgent
from app import app
from tools import evaluate_math_expression, local_file_reader_tool, python_calculator_tool


class ToolTests(unittest.TestCase):
    def test_safe_python_calculator(self) -> None:
        res = json.loads(evaluate_math_expression("sqrt(144) + round(28500 * 0.18, 2)"))
        self.assertEqual(res["result"], 5142.0)

        bad = json.loads(python_calculator_tool.invoke("__import__('os').system('echo hi')"))
        self.assertIn("error", bad)

    def test_local_file_reader_and_sandbox(self) -> None:
        listed = json.loads(local_file_reader_tool.invoke("LIST"))
        names = [f["name"] for f in listed["available_files"]]
        self.assertIn("project_budget.json", names)
        self.assertIn("q4_sales_report.csv", names)

        budget = json.loads(local_file_reader_tool.invoke("project_budget.json"))
        self.assertIn("approved_budget_usd", budget["content"])

        # Path traversal attempts only resolve basename inside workspace_files
        missing = json.loads(local_file_reader_tool.invoke("../.env"))
        self.assertIn("error", missing)


class AgentLoopTests(unittest.TestCase):
    def test_offline_compound_query_chains_all_three_tools(self) -> None:
        mock_search_payload = json.dumps(
            {
                "engine": "duckduckgo",
                "query": "LangChain official documentation",
                "results": [
                    {
                        "title": "LangChain Documentation",
                        "url": "https://python.langchain.com/docs/introduction/",
                        "snippet": "Official LangChain Python documentation.",
                    }
                ],
            }
        )
        with patch.object(tools_mod, "run_realtime_web_search", return_value=mock_search_payload):
            agent = MultiToolAgent(provider="local", max_steps=6)
            result = agent.run(
                "Read project_budget.json, calculate the remaining budget percentage using the Python calculator, "
                "and search DuckDuckGo for LangChain official documentation."
            )
            self.assertEqual(result.tools_used, ["local_file_reader", "python_calculator", "web_search"])
            self.assertEqual(len(result.steps), 3)
            self.assertIn("34.9", result.final_answer)
            self.assertIn("LangChain Documentation", result.final_answer)

    def test_llm_react_loop_parses_thought_action_observation_and_final_answer(self) -> None:
        turns = {"n": 0}

        def fake_llm(prompt: str, model: str, api_key: str | None) -> str:
            turns["n"] += 1
            if turns["n"] == 1:
                return (
                    "Thought: I need to read vendor_pricing_notes.txt first.\n"
                    "Action: local_file_reader\n"
                    "Action Input: vendor_pricing_notes.txt"
                )
            if turns["n"] == 2:
                return (
                    "Thought: Now compute 12 seats * $49 * 12 months with 15% discount.\n"
                    "Action: python_calculator\n"
                    "Action Input: round(12 * 49 * 12 * 0.85, 2)"
                )
            return (
                "Thought: I have all observations needed to answer.\n"
                "Final Answer: The discounted annual cost for 12 engineers is $5,997.60."
            )

        agent = MultiToolAgent(provider="gemini", llm_step_callable=fake_llm, max_steps=5)
        res = agent.run("Read vendor_pricing_notes.txt and compute discounted annual cost.")
        self.assertEqual(len(res.steps), 2)
        self.assertEqual(res.steps[0].action, "local_file_reader")
        self.assertEqual(res.steps[1].action, "python_calculator")
        self.assertIn("5997.6", res.steps[1].observation)
        self.assertIn("5,997.60", res.final_answer)

    def test_save_env_keys_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_env = Path(tmpdir) / ".env"
            with patch.object(agent_mod, "ENV_FILE_PATH", temp_env), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                status = agent_mod.save_env_keys(gemini_api_key="AIzaTest3", tavily_api_key="tvly-test")
                self.assertTrue(status["gemini"])
                self.assertTrue(status["tavily"])
                content = temp_env.read_text(encoding="utf-8")
                self.assertIn("GEMINI_API_KEY=AIzaTest3", content)
                self.assertIn("TAVILY_API_KEY=tvly-test", content)
                os.environ.pop("GEMINI_API_KEY", None)
                os.environ.pop("TAVILY_API_KEY", None)

    def test_cli_and_fastapi_endpoints(self) -> None:
        code = agent_cli.main(
            [
                "--query",
                "Read vendor_pricing_notes.txt and calculate the annual discounted cost.",
                "--json",
            ]
        )
        self.assertEqual(code, 0)

        client = TestClient(app)
        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Autonomous ReAct Agent Workbench", home.text)

        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(
            health.json()["tools"],
            ["web_search", "python_calculator", "local_file_reader"],
        )

        run_resp = client.post(
            "/api/run",
            json={
                "query": "Read q4_sales_report.csv and compute total net Q4 revenue after discounts.",
                "provider": "local",
            },
        )
        self.assertEqual(run_resp.status_code, 200)
        body = run_resp.json()
        self.assertEqual(body["tools_used"], ["local_file_reader", "python_calculator"])
        self.assertIn("90812.5", body["final_answer"])


if __name__ == "__main__":
    unittest.main()
