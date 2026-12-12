"""Executable CLI script to parse unstructured invoice or resume documents into validated JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline import (
    DEFAULT_MODELS,
    PipelineError,
    StructuredExtractorPipeline,
    extract_text_from_file,
)
from prompts import build_extraction_prompt
from samples import SAMPLES


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Structured LLM Prompt Pipeline & Pydantic JSON Extractor (CLI)"
    )
    parser.add_argument(
        "--type",
        dest="document_type",
        choices=["invoice", "resume"],
        required=True,
        help="Target document schema to enforce ('invoice' or 'resume').",
    )
    parser.add_argument(
        "--input",
        dest="input_file",
        type=str,
        default=None,
        help="Path to an input .txt or .pdf document. Uses built-in sample if omitted with --sample.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use the built-in complex sample document for the selected --type.",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "local"],
        default="gemini",
        help="Extraction provider: 'gemini', 'openai', or 'local' offline parser (default: gemini).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model override (defaults: gemini={DEFAULT_MODELS['gemini']}, openai={DEFAULT_MODELS['openai']}).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key (otherwise reads GEMINI_API_KEY / GOOGLE_API_KEY / OPENAI_API_KEY from env or .env).",
    )
    parser.add_argument(
        "--no-few-shot",
        action="store_true",
        help="Disable few-shot examples in the parameterized prompt.",
    )
    parser.add_argument(
        "--instructions",
        type=str,
        default="",
        help="Additional custom extraction instructions.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Number of error-guided validation repair retries (default: 2).",
    )
    parser.add_argument(
        "--preview-prompt",
        action="store_true",
        help="Print the rendered parameterized prompt and exit without calling an LLM.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output file path to write the validated JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.input_file:
        text = extract_text_from_file(args.input_file)
    elif args.sample or args.preview_prompt:
        text = SAMPLES[args.document_type]
    else:
        if not sys.stdin.isatty():
            text = sys.stdin.read().strip()
        else:
            parser.error("Provide --input <path>, --sample, or pipe document text via stdin.")
            return 2

    if args.preview_prompt:
        prompt, _ = build_extraction_prompt(
            document_type=args.document_type,
            document_text=text,
            include_few_shot=not args.no_few_shot,
            custom_instructions=args.instructions,
        )
        print(prompt)
        return 0

    try:
        pipeline = StructuredExtractorPipeline(
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            max_retries=args.max_retries,
        )
        result = pipeline.extract(
            document_type=args.document_type,
            document_text=text,
            include_few_shot=not args.no_few_shot,
            custom_instructions=args.instructions,
        )
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    formatted_json = json.dumps(result.data, indent=2)
    if args.output:
        Path(args.output).write_text(formatted_json, encoding="utf-8")
        print(
            f"Validated {args.document_type} JSON written to {args.output} "
            f"(provider={result.provider}, model={result.model}, attempts={result.attempts}, {result.elapsed_ms}ms)."
        )
    else:
        print(formatted_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
