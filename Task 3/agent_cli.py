"""Executable Console AI Agent displaying Thought -> Action -> Observation -> Final Answer."""

from __future__ import annotations

import argparse
import json
import sys

from agent import AgentError, DEFAULT_MODELS, MultiToolAgent, format_reasoning_trace


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 3: Multi-Tool Autonomous AI Agent (Console CLI)"
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Compound research query to solve. Omit to enter interactive console mode.",
    )
    parser.add_argument(
        "--provider",
        choices=["local", "gemini", "openai"],
        default="local",
        help="Reasoning engine: 'local' (Offline ReAct + live DuckDuckGo), 'gemini', or 'openai'.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Optional model override (defaults: {DEFAULT_MODELS}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=6,
        help="Maximum Thought/Action/Observation iterations (default: 6).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON trace instead of formatted console text.",
    )
    return parser


def _print_result(agent: MultiToolAgent, query: str, as_json: bool) -> int:
    try:
        result = agent.run(query)
    except (AgentError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if as_json:
        print(
            json.dumps(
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
                },
                indent=2,
            )
        )
    else:
        print(format_reasoning_trace(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    agent = MultiToolAgent(
        provider=args.provider,
        model=args.model,
        max_steps=args.max_steps,
    )

    if args.query:
        return _print_result(agent, args.query, args.json)

    print("Multi-Tool Autonomous AI Agent (Console Mode). Type 'exit' to quit.")
    while True:
        try:
            user_q = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_q or user_q.lower() in {"exit", "quit"}:
            return 0
        _print_result(agent, user_q, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
