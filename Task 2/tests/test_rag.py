"""Automated tests for Task 2 Customer Document Q&A RAG Pipeline."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

TASK2_DIR = Path(__file__).resolve().parent.parent
if str(TASK2_DIR) not in sys.path:
    sys.path.insert(0, str(TASK2_DIR))

import ask_docs
import rag_pipeline as rp
from app import app
from rag_components import (
    FAISSVectorStore,
    LocalHashingEmbeddings,
    RecursiveCharacterTextSplitter,
    load_documents_from_path,
)
from rag_pipeline import DocumentRAGPipeline


class RAGPipelineTests(unittest.TestCase):
    def test_pdf_loader_and_recursive_splitter_preserve_pages(self) -> None:
        pdf_path = TASK2_DIR / "samples" / "customer_sla_handbook.pdf"
        docs = load_documents_from_path(pdf_path)
        self.assertEqual(len(docs), 4)
        self.assertEqual([d.metadata["page"] for d in docs], [1, 2, 3, 4])

        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        self.assertGreater(len(chunks), 4)
        self.assertTrue(all("page" in c.metadata and "chunk_id" in c.metadata for c in chunks))

    def test_faiss_persistence_and_grounded_qa_with_citations(self) -> None:
        pdf_path = TASK2_DIR / "samples" / "customer_sla_handbook.pdf"
        with tempfile.TemporaryDirectory() as tmpdir:
            store_dir = Path(tmpdir)
            pipeline = DocumentRAGPipeline(storage_dir=store_dir)
            stats = pipeline.ingest_local_path(pdf_path, chunk_size=450, chunk_overlap=80)
            self.assertEqual(stats["document_count"], 1)
            self.assertGreaterEqual(stats["chunk_count"], 4)

            # Reload from disk to verify FAISS persistence
            reloaded = DocumentRAGPipeline(storage_dir=store_dir)
            self.assertEqual(reloaded.vector_store.stats()["chunk_count"], stats["chunk_count"])

            # Page 2 query: uptime SLA
            uptime_res = reloaded.ask("What is the monthly uptime guarantee for Enterprise Tier?", provider="local")
            self.assertIn("99.95%", uptime_res.answer)
            self.assertIn("Page 2", uptime_res.answer)
            self.assertTrue(any(c.page == 2 for c in uptime_res.citations))

            # Page 4 query: refund policy
            refund_res = reloaded.ask("How many days do annual customers have to request a full refund?", provider="local")
            self.assertIn("30", refund_res.answer)
            self.assertIn("Page 4", refund_res.answer)

            # Out-of-scope query must refuse rather than hallucinate
            off_topic = reloaded.ask("Who won the 1998 World Cup football final?", provider="local")
            self.assertIn("could not find that information", off_topic.answer.lower())

    def test_llm_answer_callable_receives_retrieved_page_context(self) -> None:
        pdf_path = TASK2_DIR / "samples" / "customer_sla_handbook.pdf"
        captured: dict[str, str] = {}

        def fake_llm(prompt_text: str, model_name: str, api_key: str | None) -> str:
            captured["prompt"] = prompt_text
            return "P1 initial response SLA is 15 minutes for Enterprise [Source: customer_sla_handbook.pdf, Page 3]."

        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = DocumentRAGPipeline(storage_dir=Path(tmpdir), answer_callable=fake_llm)
            pipeline.ingest_local_path(pdf_path)
            res = pipeline.ask("What is the P1 initial response SLA?", provider="gemini")
            self.assertIn("Page 3", res.answer)
            self.assertIn("RETRIEVED DOCUMENT CONTEXT:", captured["prompt"])
            self.assertIn("customer_sla_handbook.pdf", captured["prompt"])

    def test_save_env_keys_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_env = Path(tmpdir) / ".env"
            with patch.object(rp, "ENV_FILE_PATH", temp_env), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                status = rp.save_env_keys(gemini_api_key="AIzaDummyTask2Key", openai_api_key="")
                self.assertTrue(status["gemini"])
                self.assertFalse(status["openai"])
                self.assertIn("GEMINI_API_KEY=AIzaDummyTask2Key", temp_env.read_text(encoding="utf-8"))
                os.environ.pop("GEMINI_API_KEY", None)

    def test_cli_script_runs_on_sample_pdf(self) -> None:
        pdf_path = str(TASK2_DIR / "samples" / "customer_sla_handbook.pdf")
        code = ask_docs.main(["--docs", pdf_path, "--question", "What is the refund window?", "--json"])
        self.assertEqual(code, 0)

    def test_fastapi_app_endpoints(self) -> None:
        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("Customer Document Q&amp;A Workbench", home.text)
            self.assertIn("floatingKeysDock", home.text)

            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertGreaterEqual(health.json()["index_stats"]["chunk_count"], 4)

            ask_resp = client.post(
                "/api/ask",
                json={
                    "question": "Who do unresolved P1 tickets escalate to after 60 minutes?",
                    "provider": "local",
                    "top_k": 4,
                },
            )
            self.assertEqual(ask_resp.status_code, 200)
            body = ask_resp.json()
            self.assertIn("Page 3", body["answer"])
            self.assertTrue(len(body["citations"]) >= 1)


if __name__ == "__main__":
    unittest.main()
