# Task 1: Structured LLM Prompt Pipeline & JSON Extractor

An executable Python 3 CLI and FastAPI web application that connects to **Google Gemini** (`google-generativeai`) or **OpenAI**, builds **parameterized few-shot prompt templates**, and enforces **strict Pydantic v2 JSON schema validation** (with automatic error-guided retry/repair) for **invoice** and **resume** analysis.

## Project Structure

- `schemas.py` — Strict Pydantic v2 models (`InvoiceSchema`, `ResumeSchema`) with field & model validators.
- `prompts.py` — Parameterized prompt templates (`ParameterizedPromptTemplate`) with curated few-shot examples and repair prompts.
- `pipeline.py` — `StructuredExtractorPipeline` connecting Gemini/OpenAI, cleaning JSON output, validating via Pydantic, and retrying with validation error feedback.
- `extract.py` — Executable CLI script for parsing `.txt`, `.pdf`, or stdin documents into validated JSON.
- `app.py` — FastAPI backend serving a clean white-original web UI (`templates/index.html`, `static/styles.css`) and REST endpoints.
- `samples/` — Sample unstructured invoice and resume documents.
- `tests/test_pipeline.py` — Automated unit & API tests.

## Quick Start

1. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` (or `OPENAI_API_KEY`):
   ```powershell
   Copy-Item .env.example .env
   ```

2. Run the Web UI:
   ```powershell
   python app.py
   ```
   Open `http://127.0.0.1:8000` in your browser.

3. Run the CLI Script:
   ```powershell
   # Preview parameterized few-shot prompt without calling an API
   python extract.py --type invoice --sample --preview-prompt

   # Extract validated JSON from a file using Gemini
   python extract.py --type invoice --input samples/sample_invoice.txt --provider gemini --output invoice_out.json

   # Extract validated JSON from a resume using OpenAI
   python extract.py --type resume --input samples/sample_resume.txt --provider openai
   ```

4. Run Automated Tests:
   ```powershell
   python -m unittest discover -s tests -v
   ```
