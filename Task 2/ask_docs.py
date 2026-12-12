"""Executable CLI script for Customer Document Q&A RAG Pipeline (Task 2)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from rag_pipeline import DEFAULT_MODELS, DocumentRAGPipeline, RAGError


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Customer Document Q&A Assistant with LangChain + FAISS Vector Embeddings (CLI)"
    )
    parser.add_argument(
        "--docs",
        nargs="+",
        required=True,
        help="One or more PDF, DOCX, TXT, or MD files to load and index.",
    )
    parser.add_argument(
        "--question",
        "-q",
        required=True,
        help="Question to answer strictly from the loaded documents.",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "local"],
        default="local",
        help="Answering engine: 'gemini', 'openai', or 'local' offline RAG (default: local).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Optional model override (defaults: {DEFAULT_MODELS}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="RecursiveCharacterTextSplitter chunk size (default: 500).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=100,
        help="RecursiveCharacterTextSplitter chunk overlap (default: 100).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of FAISS chunks to retrieve (default: 4).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON with citations.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmpdir:
        pipeline = DocumentRAGPipeline(storage_dir=Path(tmpdir))
        try:
            for doc_path in args.docs:
                pipeline.ingest_local_path(
                    doc_path,
                    chunk_size=args.chunk_size,
                    chunk_overlap=args.chunk_overlap,
                )
            result = pipeline.ask(
                args.question,
                provider=args.provider,
                model=args.model,
                top_k=args.top_k,
            )
        except (FileNotFoundError, RAGError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    if args.json:
        print(
            json.dumps(
                {
                    "question": result.question,
                    "answer": result.answer,
                    "provider": result.provider,
                    "model": result.model,
                    "elapsed_ms": result.elapsed_ms,
                    "citations": [
                        {
                            "source": c.source,
                            "page": c.page,
                            "chunk_id": c.chunk_id,
                            "score": round(c.score, 4),
                            "excerpt": c.excerpt,
                        }
                        for c in result.citations
                    ],
                },
                indent=2,
            )
        )
    else:
        print(f"Question: {result.question}\n")
        print(f"Answer:\n{result.answer}\n")
        print("Retrieved Source Passages:")
        for idx, c in enumerate(result.citations, start=1):
            print(f"  [{idx}] {c.source} · Page {c.page} · score={c.score:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
