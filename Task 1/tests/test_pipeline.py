"""Automated tests for schemas, parameterized prompts, retry-repair pipeline, CLI, and FastAPI app."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

# Ensure Task 1 directory is importable
TASK_DIR = Path(__file__).resolve().parent.parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

import extract as cli_module
from app import app
from pipeline import SchemaValidationFailedError, StructuredExtractorPipeline, clean_json_text
from prompts import build_extraction_prompt
from samples import SAMPLES
from schemas import InvoiceSchema, ResumeSchema


VALID_INVOICE_PAYLOAD = {
    "document_type": "invoice",
    "invoice_number": "INV-2026-0891",
    "purchase_order_number": "PO-NTX-4412",
    "issue_date": "2026-03-14",
    "due_date": "2026-04-13",
    "currency": "usd",
    "vendor": {
        "name": "ACME Infrastructure & Cloud Services LLC",
        "address": "742 Evergreen Terrace, Austin, TX",
        "email": "ar@acmecloud.io",
        "phone": "+1 (512) 555-0194",
        "tax_id": "74-8829103",
    },
    "bill_to": {
        "name": "NexaTech Analytics Corp.",
        "address": "Seattle, WA",
        "email": "ap@nexatech.ai",
        "phone": None,
        "tax_id": "WA-991204",
    },
    "line_items": [
        {
            "description": "Managed Kubernetes Cluster",
            "quantity": 3,
            "unit_price": 1250.0,
            "tax_rate_percent": 8.25,
            "line_total": 3750.0,
        }
    ],
    "subtotal": 3750.0,
    "discount_amount": 0.0,
    "tax_amount": 309.38,
    "shipping_amount": 0.0,
    "total_amount": 4059.38,
    "payment_terms": "Net 30 Days",
    "payment_instructions": "ACH Routing 021000021",
    "notes": None,
}


VALID_RESUME_PAYLOAD = {
    "document_type": "resume",
    "full_name": "Ananya Sharma",
    "headline": "Senior Applied AI & Python Engineer",
    "email": "ananya.sharma.ai@example.com",
    "phone": "+91 98201 44519",
    "location": "Bengaluru, India",
    "links": ["https://github.com/ananyasharma-ai"],
    "summary": "Applied GenAI engineer.",
    "total_experience_years": 4.5,
    "skills": {
        "technical": ["Python", "FastAPI", "Pydantic"],
        "soft": ["Mentoring"],
        "languages": ["English"],
    },
    "experience": [
        {
            "company": "Veridian Data Systems",
            "role": "Lead GenAI Engineer",
            "location": "Bengaluru",
            "start_date": "2024-05",
            "end_date": "Present",
            "highlights": ["Designed a Pydantic-enforced extraction pipeline."],
        }
    ],
    "education": [
        {
            "institution": "RV College of Engineering",
            "degree": "B.E.",
            "field_of_study": "Computer Science",
            "graduation_year": "2022",
            "grade_or_gpa": "9.12 / 10",
        }
    ],
    "projects": [],
    "certifications": ["Google Cloud Certified Professional Machine Learning Engineer"],
}


class SchemaAndPromptTests(unittest.TestCase):
    def test_invoice_schema_normalizes_currency_and_rejects_bad_input(self) -> None:
        model = InvoiceSchema.model_validate(VALID_INVOICE_PAYLOAD)
        self.assertEqual(model.currency, "USD")

        bad = dict(VALID_INVOICE_PAYLOAD, currency="INVALID", line_items=[])
        with self.assertRaises(ValidationError):
            InvoiceSchema.model_validate(bad)

    def test_resume_schema_validation(self) -> None:
        model = ResumeSchema.model_validate(VALID_RESUME_PAYLOAD)
        self.assertEqual(model.full_name, "Ananya Sharma")
        self.assertEqual(model.skills.technical, ["Python", "FastAPI", "Pydantic"])

    def test_parameterized_prompt_contains_schema_and_few_shot(self) -> None:
        prompt, schema = build_extraction_prompt(
            document_type="invoice",
            document_text=SAMPLES["invoice"],
            include_few_shot=True,
            custom_instructions="Keep vendor tax_id verbatim.",
        )
        self.assertIn("InvoiceSchema", prompt)
        self.assertIn("FEW-SHOT EXAMPLES", prompt)
        self.assertIn("Keep vendor tax_id verbatim.", prompt)
        self.assertIn("INV-2026-0891", prompt)
        self.assertIn("properties", schema)

    def test_clean_json_text_strips_markdown_fences(self) -> None:
        wrapped = "Here is the output:\n```json\n{\"a\": 1}\n```\n"
        self.assertEqual(clean_json_text(wrapped), '{"a": 1}')


class PipelineRetryTests(unittest.TestCase):
    def test_pipeline_repairs_invalid_output_on_retry(self) -> None:
        calls = {"count": 0}

        def fake_llm(prompt: str, model: str, api_key: str | None, temp: float) -> str:
            calls["count"] += 1
            if calls["count"] == 1:
                # Missing required 'invoice_number' and invalid currency
                bad_payload = dict(VALID_INVOICE_PAYLOAD)
                del bad_payload["invoice_number"]
                bad_payload["currency"] = "12"
                return json.dumps(bad_payload)
            return f"```json\n{json.dumps(VALID_INVOICE_PAYLOAD)}\n```"

        pipeline = StructuredExtractorPipeline(provider="gemini", max_retries=2, llm_callable=fake_llm)
        result = pipeline.extract("invoice", SAMPLES["invoice"])
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.data["invoice_number"], "INV-2026-0891")
        self.assertEqual(result.data["currency"], "USD")

    def test_pipeline_raises_after_exhausting_retries(self) -> None:
        def always_broken(prompt: str, model: str, api_key: str | None, temp: float) -> str:
            return '{"document_type": "invoice"}'

        pipeline = StructuredExtractorPipeline(provider="openai", max_retries=1, llm_callable=always_broken)
        with self.assertRaises(SchemaValidationFailedError):
            pipeline.extract("invoice", SAMPLES["invoice"])


class WebAndCLITests(unittest.TestCase):
    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Structured LLM Prompt Pipeline", home.text)

        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        preview = client.post(
            "/api/preview-prompt",
            json={"document_type": "resume", "document_text": "", "include_few_shot": True},
        )
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.json()["schema_name"], "ResumeSchema")

    def test_cli_preview_prompt_exits_zero(self) -> None:
        exit_code = cli_module.main(["--type", "resume", "--sample", "--preview-prompt"])
        self.assertEqual(exit_code, 0)

    def test_local_third_mode_extracts_validated_invoice_and_resume(self) -> None:
        client = TestClient(app)

        inv_resp = client.post(
            "/api/extract",
            data={
                "document_type": "invoice",
                "provider": "local",
                "document_text": SAMPLES["invoice"],
            },
        )
        self.assertEqual(inv_resp.status_code, 200)
        inv_json = inv_resp.json()
        self.assertEqual(inv_json["status"], "validated")
        self.assertEqual(inv_json["data"]["invoice_number"], "INV-2026-0891")
        self.assertEqual(inv_json["data"]["total_amount"], 6179.98)

        res_resp = client.post(
            "/api/extract",
            data={
                "document_type": "resume",
                "provider": "local",
                "document_text": SAMPLES["resume"],
            },
        )
        self.assertEqual(res_resp.status_code, 200)
        res_json = res_resp.json()
        self.assertEqual(res_json["status"], "validated")
        self.assertEqual(res_json["data"]["full_name"], "Ananya Sharma")
        self.assertGreaterEqual(len(res_json["data"]["experience"]), 3)

    def test_save_env_keys_updates_temp_env_file(self) -> None:
        import pipeline as pl

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_env = Path(tmpdir) / ".env"
            with patch.object(pl, "ENV_FILE_PATH", temp_env), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                os.environ.pop("OPENAI_API_KEY", None)
                status = pl.save_env_keys(gemini_api_key="AIzaTestDummyKey123", openai_api_key="")
                self.assertTrue(status["gemini"])
                self.assertFalse(status["openai"])
                self.assertIn("GEMINI_API_KEY=AIzaTestDummyKey123", temp_env.read_text(encoding="utf-8"))
                os.environ.pop("GEMINI_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
