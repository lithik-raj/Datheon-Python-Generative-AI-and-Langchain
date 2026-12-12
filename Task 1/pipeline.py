"""Structured LLM Prompt Pipeline and Pydantic JSON Extractor."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError
from pypdf import PdfReader

from prompts import DocumentType, build_extraction_prompt, build_repair_prompt
from schemas import DOCUMENT_SCHEMAS

ENV_FILE_PATH = Path(__file__).resolve().parent / ".env"

# Load .env from Task 1 directory if present
load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "local": "deterministic-regex-v1",
}

_PLACEHOLDER_PREFIXES = ("your_", "replace_with", "changeme")


class PipelineError(RuntimeError):
    """Base error raised during LLM invocation or strict schema validation."""


class MissingAPIKeyError(PipelineError):
    """Raised when the selected LLM provider has no configured API key."""


class SchemaValidationFailedError(PipelineError):
    """Raised when LLM output fails Pydantic validation after all retries."""


@dataclass
class ExtractionResult:
    """Complete result returned by the extraction pipeline."""

    document_type: DocumentType
    provider: str
    model: str
    data: dict[str, Any]
    validated_model: BaseModel
    prompt_preview: str
    attempts: int
    elapsed_ms: int
    raw_responses: list[str] = field(default_factory=list)


def _is_configured_secret(value: Optional[str]) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    return not cleaned.lower().startswith(_PLACEHOLDER_PREFIXES)


def get_provider_status() -> dict[str, bool]:
    """Report which providers have non-empty API keys configured in the environment."""
    return {
        "gemini": _is_configured_secret(os.getenv("GEMINI_API_KEY"))
        or _is_configured_secret(os.getenv("GOOGLE_API_KEY")),
        "openai": _is_configured_secret(os.getenv("OPENAI_API_KEY")),
        "local": True,
    }


def save_env_keys(
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
) -> dict[str, bool]:
    """Persist GEMINI_API_KEY and/or OPENAI_API_KEY into Task 1/.env and reload environment."""
    existing: dict[str, str] = {}
    if ENV_FILE_PATH.exists():
        for raw_line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            existing[k.strip()] = v.strip()

    def _sanitize(val: str) -> str:
        return val.replace("\r", "").replace("\n", "").strip()

    if gemini_api_key is not None:
        cleaned_gemini = _sanitize(gemini_api_key)
        if cleaned_gemini:
            existing["GEMINI_API_KEY"] = cleaned_gemini
            os.environ["GEMINI_API_KEY"] = cleaned_gemini
        else:
            existing.pop("GEMINI_API_KEY", None)
            os.environ.pop("GEMINI_API_KEY", None)

    if openai_api_key is not None:
        cleaned_openai = _sanitize(openai_api_key)
        if cleaned_openai:
            existing["OPENAI_API_KEY"] = cleaned_openai
            os.environ["OPENAI_API_KEY"] = cleaned_openai
        else:
            existing.pop("OPENAI_API_KEY", None)
            os.environ.pop("OPENAI_API_KEY", None)

    lines = [
        "# API keys for Structured LLM Prompt Pipeline & JSON Extractor",
        f"GEMINI_API_KEY={existing.get('GEMINI_API_KEY', '')}",
        f"OPENAI_API_KEY={existing.get('OPENAI_API_KEY', '')}",
    ]
    for extra_key, extra_val in existing.items():
        if extra_key not in {"GEMINI_API_KEY", "OPENAI_API_KEY"}:
            lines.append(f"{extra_key}={extra_val}")

    try:
        ENV_FILE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    except OSError:
        # Read-only filesystem (e.g., serverless runtime): keep keys in process os.environ
        pass
    return get_provider_status()


def extract_text_from_file(file_path: str | Path) -> str:
    """Read plain text or extract text from a PDF file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages).strip()
        if not text:
            raise PipelineError(f"PDF '{path.name}' contains no extractable text.")
        return text

    return path.read_text(encoding="utf-8", errors="replace").strip()


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract text from uploaded file bytes (.txt, .md, .csv, .pdf)."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from io import BytesIO

        reader = PdfReader(BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages).strip()
        if not text:
            raise PipelineError(f"Uploaded PDF '{filename}' contains no extractable text.")
        return text

    return content.decode("utf-8", errors="replace").strip()


def clean_json_text(raw_text: str) -> str:
    """Strip markdown code fences or surrounding prose to isolate a JSON object."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def _call_gemini(
    prompt: str,
    model_name: str,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
) -> str:
    """Invoke Google Gemini via the google-generativeai Python SDK."""
    resolved_key = ""
    for candidate in (api_key, os.getenv("GEMINI_API_KEY"), os.getenv("GOOGLE_API_KEY")):
        if _is_configured_secret(candidate):
            resolved_key = (candidate or "").strip()
            break

    if not resolved_key:
        raise MissingAPIKeyError(
            "Google Gemini API key not found. Click 'Configure .env Keys' in the header to save GEMINI_API_KEY, "
            "paste it in the API Key field, or switch Provider to 'Local Rule-Based Parser (Offline)'."
        )

    try:
        import google.generativeai as genai

        genai.configure(api_key=resolved_key)
        generation_config = genai.GenerationConfig(
            temperature=temperature,
            response_mime_type="application/json",
        )
        model = genai.GenerativeModel(model_name=model_name, generation_config=generation_config)
        response = model.generate_content(prompt)
        text = getattr(response, "text", None)
    except ImportError:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, params={"key": resolved_key}, json=payload)
            if resp.status_code >= 400:
                raise PipelineError(f"Gemini API error ({resp.status_code}): {resp.text}")
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content", {}).get("parts") or []) if candidates else []
            text = "".join(p.get("text", "") for p in parts).strip()

    if not text:
        raise PipelineError("Gemini returned an empty response.")
    return text


def _call_openai(
    prompt: str,
    model_name: str,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
) -> str:
    """Invoke OpenAI Chat Completions (uses openai SDK if installed, else httpx)."""
    resolved_key = ""
    for candidate in (api_key, os.getenv("OPENAI_API_KEY")):
        if _is_configured_secret(candidate):
            resolved_key = (candidate or "").strip()
            break

    if not resolved_key:
        raise MissingAPIKeyError(
            "OpenAI API key not found. Click 'Configure .env Keys' in the header to save OPENAI_API_KEY, "
            "paste it in the API Key field, or switch Provider to 'Local Rule-Based Parser (Offline)'."
        )

    try:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=resolved_key)
        completion = client.chat.completions.create(
            model=model_name,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You return only strictly valid JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
        )
        content = completion.choices[0].message.content
        if not content:
            raise PipelineError("OpenAI returned an empty response.")
        return content
    except ImportError:
        headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You return only strictly valid JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            if resp.status_code >= 400:
                raise PipelineError(f"OpenAI API error ({resp.status_code}): {resp.text}")
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
            if not content:
                raise PipelineError("OpenAI returned an empty response.")
            return content


def _extract_doc_from_prompt(prompt: str) -> tuple[str, str]:
    match = re.search(
        r'DOCUMENT TO EXTRACT \((invoice|resume)\):\s*"""\s*(.*?)\s*"""',
        prompt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).lower(), match.group(2).strip()
    return "invoice", prompt.strip()


def _parse_money(raw: str) -> float:
    cleaned = re.sub(r"[^\d.\-]", "", raw)
    return abs(float(cleaned)) if cleaned else 0.0


def _normalize_date_str(raw: str) -> str:
    from datetime import datetime

    text = raw.strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return text


def _local_parse_invoice(text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    inv_match = re.search(r"(?:INVOICE\s*#?|INV[-:\s#]*)\s*([A-Z0-9\-]+)", text, re.IGNORECASE)
    po_match = re.search(r"(?:PO\s*(?:Reference|Number|#)?[:\s]+)([A-Z0-9\-]+)", text, re.IGNORECASE)
    issue_match = re.search(
        r"(?:Issued\s*On|Issue\s*Date|Date)[:\s]+([A-Za-z0-9,/\-\s]+?)(?:\s{2,}|Payment|Due|\n|$)",
        text,
        re.IGNORECASE,
    )
    due_match = re.search(
        r"(?:Payment\s*Due|Due\s*Date|Due)[:\s]+([A-Za-z0-9,/\-\s]+?)(?:\s{2,}|Currency|Terms|\n|$)",
        text,
        re.IGNORECASE,
    )
    curr_match = re.search(r"Currency[:\s]+([A-Z]{3})", text, re.IGNORECASE)
    terms_match = re.search(r"Terms[:\s]+([^\n]+)", text, re.IGNORECASE)
    remit_match = re.search(r"(?:Remittance|Payment\s*Instructions|Wire)[:\s]+([^\n]+)", text, re.IGNORECASE)
    notes_match = re.search(r"Notes?[:\s]+([^\n]+)", text, re.IGNORECASE)

    currency = curr_match.group(1).upper() if curr_match else "USD"
    if not curr_match:
        if "₹" in text or "INR" in text:
            currency = "INR"
        elif "€" in text or "EUR" in text:
            currency = "EUR"
        elif "£" in text or "GBP" in text:
            currency = "GBP"

    bill_idx = next((i for i, ln in enumerate(lines) if re.search(r"^(?:BILLED\s*TO|BILL\s*TO)[:\s]*$", ln, re.I)), -1)
    vendor_lines = lines[:4]
    vendor_name = vendor_lines[0] if vendor_lines else "Unknown Vendor"
    vendor_block = "\n".join(vendor_lines)
    vendor_email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", vendor_block)
    vendor_phone = re.search(r"\+?\d[\d\s\-()]{7,}\d", vendor_block)
    vendor_tax = re.search(r"(?:Tax\s*ID|EIN|VAT|GST)[:/\s]+([A-Z0-9\-]+)", vendor_block, re.I)

    bill_name = "Unknown Client"
    bill_addr = None
    bill_email = None
    bill_tax = None
    if bill_idx != -1:
        bill_slice = []
        for ln in lines[bill_idx + 1 : bill_idx + 6]:
            if re.match(r"^(?:SUMMARY|ITEMS|DESCRIPTION|[-=]{4,})", ln, re.I):
                break
            bill_slice.append(ln)
        if bill_slice:
            bill_name = bill_slice[0]
            bill_block = "\n".join(bill_slice)
            em = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", bill_block)
            tx = re.search(r"(?:VAT/Tax\s*ID|Tax\s*ID|VAT|GST)[:/\s]+([A-Z0-9\-]+)", bill_block, re.I)
            bill_email = em.group(0) if em else None
            bill_tax = tx.group(1) if tx else None
            addr_candidates = [ln for ln in bill_slice[1:] if not ln.lower().startswith("attn:") and "@" not in ln]
            if addr_candidates:
                bill_addr = addr_candidates[0]

    line_items: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        m_item = re.match(r"^\d+[.)]\s+(.+)$", lines[i])
        if m_item:
            desc = m_item.group(1).strip()
            detail_line = lines[i + 1] if i + 1 < len(lines) else ""
            combined = f"{desc} {detail_line}"
            qty_m = re.search(r"Qty[:\s]+([\d,.]+)", combined, re.I)
            rate_m = re.search(r"(?:Unit\s*Rate|Unit\s*Price|Rate|x)[:\s]*[$€£₹]?\s*([\d,.]+)", combined, re.I)
            tax_m = re.search(r"Tax[:\s]+([\d.]+)\s*%", combined, re.I)
            tot_m = re.search(r"(?:Line\s*Total|=)[:\s]*[$€£₹]?\s*([\d,.]+)", combined, re.I)
            if qty_m or rate_m or tot_m:
                qty = _parse_money(qty_m.group(1)) if qty_m else 1.0
                unit_price = _parse_money(rate_m.group(1)) if rate_m else 0.0
                line_total = _parse_money(tot_m.group(1)) if tot_m else round(qty * unit_price, 2)
                if unit_price == 0.0 and qty > 0 and line_total > 0:
                    unit_price = round(line_total / qty, 2)
                line_items.append(
                    {
                        "description": re.sub(r"\s*\(Qty.*$", "", desc).strip(),
                        "quantity": qty if qty > 0 else 1.0,
                        "unit_price": unit_price,
                        "tax_rate_percent": float(tax_m.group(1)) if tax_m else None,
                        "line_total": line_total,
                    }
                )
        i += 1

    if not line_items:
        line_items.append(
            {
                "description": "Extracted Document Charges",
                "quantity": 1.0,
                "unit_price": 0.0,
                "tax_rate_percent": None,
                "line_total": 0.0,
            }
        )

    sub_m = re.search(r"(?mi)^[^\n]*Subtotal[:\s]*[$€£₹]?\s*([\d,.]+)", text)
    disc_m = re.search(r"(?mi)^[^\n]*Discount[:\s\-]*[$€£₹]?\s*([\d,.]+)", text)
    tax_m = re.search(
        r"(?mi)^(?:Estimated\s+Sales\s+Tax|Sales\s+Tax|Total\s+Tax|Tax(?:\s*\([^)]+\))?)[:\s]*[$€£₹]?\s*([\d,.]+)",
        text,
    )
    ship_m = re.search(r"(?mi)^[^\n]*Shipping[:\s]*[$€£₹]?\s*([\d,.]+)", text)
    tot_m = re.search(
        r"(?mi)^(?:TOTAL\s+AMOUNT\s+DUE|Total\s+Due|Grand\s+Total|Total)[:\s]*[$€£₹]?\s*([\d,.]+)",
        text,
    )

    subtotal = _parse_money(sub_m.group(1)) if sub_m else round(sum(x["line_total"] for x in line_items), 2)
    discount = _parse_money(disc_m.group(1)) if disc_m else 0.0
    tax_amt = _parse_money(tax_m.group(1)) if tax_m else 0.0
    ship_amt = _parse_money(ship_m.group(1)) if ship_m else 0.0
    total_amt = _parse_money(tot_m.group(1)) if tot_m else round(subtotal - discount + tax_amt + ship_amt, 2)

    return {
        "document_type": "invoice",
        "invoice_number": inv_match.group(1) if inv_match else "UNKNOWN-INV",
        "purchase_order_number": po_match.group(1) if po_match else None,
        "issue_date": _normalize_date_str(issue_match.group(1)) if issue_match else "2026-01-01",
        "due_date": _normalize_date_str(due_match.group(1)) if due_match else None,
        "currency": currency,
        "vendor": {
            "name": vendor_name,
            "address": vendor_lines[1].split("|")[0].strip() if len(vendor_lines) > 1 else None,
            "email": vendor_email.group(0) if vendor_email else None,
            "phone": vendor_phone.group(0).strip() if vendor_phone else None,
            "tax_id": vendor_tax.group(1) if vendor_tax else None,
        },
        "bill_to": {
            "name": bill_name,
            "address": bill_addr,
            "email": bill_email,
            "phone": None,
            "tax_id": bill_tax,
        },
        "line_items": line_items,
        "subtotal": subtotal,
        "discount_amount": discount,
        "tax_amount": tax_amt,
        "shipping_amount": ship_amt,
        "total_amount": total_amt,
        "payment_terms": terms_match.group(1).strip() if terms_match else None,
        "payment_instructions": remit_match.group(1).strip() if remit_match else None,
        "notes": notes_match.group(1).strip() if notes_match else None,
    }


def _local_parse_resume(text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    full_name = lines[0].title() if lines and lines[0].isupper() else (lines[0] if lines else "Unknown Candidate")
    headline = lines[1] if len(lines) > 1 and "@" not in lines[1] and "|" not in lines[1] else None

    email_m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone_m = re.search(r"\+?\d[\d\s\-()]{8,}\d", text)
    links = re.findall(r"(?:https?://|github\.com/|linkedin\.com/)[^\s|,]+", text, re.I)

    loc = None
    for ln in lines[:5]:
        if "|" in ln and ("@" in ln or re.search(r"\d{5}", ln)):
            loc = ln.split("|")[0].strip()
            break

    yrs_m = re.search(r"(\d+(?:\.\d+)?)\+?\s*years?\s+of\s+experience", text, re.I)
    total_years = float(yrs_m.group(1)) if yrs_m else None

    headings = {
        "PROFESSIONAL PROFILE",
        "SUMMARY",
        "CORE COMPETENCIES",
        "SKILLS",
        "EXPERIENCE",
        "EDUCATION",
        "SELECTED PROJECTS",
        "PROJECTS",
        "CERTIFICATIONS",
    }
    sections: dict[str, list[str]] = {}
    current = "HEADER"
    for ln in lines:
        upper = ln.upper().rstrip(":")
        if upper in headings:
            current = upper
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(ln)

    summary_lines = sections.get("PROFESSIONAL PROFILE") or sections.get("SUMMARY") or []
    summary = " ".join(summary_lines).strip() or None

    skill_lines = sections.get("CORE COMPETENCIES") or sections.get("SKILLS") or []
    tech_skills: list[str] = []
    soft_skills: list[str] = []
    human_langs: list[str] = []
    for sl in skill_lines:
        if sl.lower().startswith("soft"):
            raw = sl.split(":", 1)[1] if ":" in sl else sl
            soft_skills.extend([s.strip() for s in raw.split(",") if s.strip()])
        elif sl.lower().startswith("language"):
            raw = sl.split(":", 1)[1] if ":" in sl else sl
            human_langs.extend([s.strip() for s in raw.split(",") if s.strip()])
        else:
            raw = sl.split(":", 1)[1] if ":" in sl else sl
            tech_skills.extend([s.strip() for s in raw.split(",") if s.strip()])

    experience: list[dict[str, Any]] = []
    for ln in sections.get("EXPERIENCE", []):
        if "|" in ln and not ln.startswith("-"):
            parts = [p.strip() for p in ln.split("|")]
            role = parts[0] if len(parts) > 0 else "Role"
            company = parts[1] if len(parts) > 1 else "Company"
            loc_part = parts[2] if len(parts) > 3 else None
            date_part = parts[-1] if len(parts) >= 3 else ""
            d_split = re.split(r"\s*[-–]\s*", date_part, maxsplit=1)
            start_d = d_split[0].strip() if d_split and d_split[0].strip() else "Unknown"
            end_d = d_split[1].strip() if len(d_split) > 1 and d_split[1].strip() else "Present"
            experience.append(
                {
                    "company": company,
                    "role": role,
                    "location": loc_part,
                    "start_date": start_d,
                    "end_date": end_d,
                    "highlights": [],
                }
            )
        elif ln.startswith("-") and experience:
            experience[-1]["highlights"].append(ln.lstrip("- ").strip())

    education: list[dict[str, Any]] = []
    for ln in sections.get("EDUCATION", []):
        parts = [p.strip() for p in ln.split("|")]
        deg_part = parts[0]
        field_study = None
        if " in " in deg_part:
            deg_only, field_study = deg_part.split(" in ", 1)
        else:
            deg_only = deg_part
        education.append(
            {
                "institution": parts[1] if len(parts) > 1 else "Unknown Institution",
                "degree": deg_only.strip(),
                "field_of_study": field_study.strip() if field_study else None,
                "graduation_year": parts[2] if len(parts) > 2 else None,
                "grade_or_gpa": parts[3] if len(parts) > 3 else None,
            }
        )

    projects: list[dict[str, Any]] = []
    for ln in sections.get("SELECTED PROJECTS") or sections.get("PROJECTS") or []:
        m_proj = re.match(r"^\d+[.)]\s+(.+)$", ln)
        if m_proj:
            title_raw = m_proj.group(1).strip()
            url_m = re.search(r"\((https?://[^)]+)\)", title_raw)
            proj_name = re.sub(r"\s*\(https?://[^)]+\)", "", title_raw).strip()
            projects.append(
                {
                    "name": proj_name,
                    "description": proj_name,
                    "technologies": [],
                    "url": url_m.group(1) if url_m else None,
                }
            )
        elif projects:
            if ln.lower().startswith("stack:"):
                projects[-1]["technologies"] = [s.strip() for s in ln.split(":", 1)[1].split(",") if s.strip()]
            elif projects[-1]["description"] == projects[-1]["name"]:
                projects[-1]["description"] = ln

    certs = [ln.lstrip("- ").strip() for ln in sections.get("CERTIFICATIONS", [])]

    return {
        "document_type": "resume",
        "full_name": full_name,
        "headline": headline,
        "email": email_m.group(0) if email_m else None,
        "phone": phone_m.group(0).strip() if phone_m else None,
        "location": loc,
        "links": links,
        "summary": summary,
        "total_experience_years": total_years,
        "skills": {
            "technical": tech_skills,
            "soft": soft_skills,
            "languages": human_langs,
        },
        "experience": experience,
        "education": education,
        "projects": projects,
        "certifications": certs,
    }


def _call_local_parser(
    prompt: str,
    model_name: str,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
) -> str:
    """Deterministic offline rule-based extractor (no external API key required)."""
    doc_type, doc_text = _extract_doc_from_prompt(prompt)
    payload = _local_parse_resume(doc_text) if doc_type == "resume" else _local_parse_invoice(doc_text)
    return json.dumps(payload, indent=2)


LLMCallable = Callable[[str, str, Optional[str], float], str]

PROVIDER_REGISTRY: dict[str, LLMCallable] = {
    "gemini": _call_gemini,
    "openai": _call_openai,
    "local": _call_local_parser,
}


class StructuredExtractorPipeline:
    """End-to-end parameterized prompt builder, LLM caller, and Pydantic validator."""

    def __init__(
        self,
        provider: str = "gemini",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_retries: int = 2,
        llm_callable: Optional[LLMCallable] = None,
    ) -> None:
        normalized_provider = provider.strip().lower()
        if llm_callable is None and normalized_provider not in PROVIDER_REGISTRY:
            raise ValueError(
                f"Unsupported provider '{provider}'. Choose 'gemini', 'openai', or 'local'."
            )

        self.provider = normalized_provider
        self.model = (model or "").strip() or DEFAULT_MODELS.get(normalized_provider, "gemini-2.5-flash")
        self.api_key = api_key
        self.temperature = temperature
        self.max_retries = max(0, max_retries)
        self._llm_call = llm_callable or PROVIDER_REGISTRY[normalized_provider]

    def extract(
        self,
        document_type: DocumentType,
        document_text: str,
        *,
        include_few_shot: bool = True,
        custom_instructions: str = "",
    ) -> ExtractionResult:
        """Run the parameterized prompt pipeline and enforce strict Pydantic validation."""
        cleaned_text = document_text.strip()
        if not cleaned_text:
            raise PipelineError("Document text is empty. Provide unstructured text or upload a file.")

        schema_cls = DOCUMENT_SCHEMAS[document_type]
        prompt, _ = build_extraction_prompt(
            document_type=document_type,
            document_text=cleaned_text,
            include_few_shot=include_few_shot,
            custom_instructions=custom_instructions,
        )

        started = time.perf_counter()
        raw_responses: list[str] = []
        current_prompt = prompt
        last_error = ""

        for attempt in range(1, self.max_retries + 2):
            raw_output = self._llm_call(current_prompt, self.model, self.api_key, self.temperature)
            raw_responses.append(raw_output)
            candidate_json = clean_json_text(raw_output)

            try:
                parsed_obj = json.loads(candidate_json)
                validated = schema_cls.model_validate(parsed_obj)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                return ExtractionResult(
                    document_type=document_type,
                    provider=self.provider,
                    model=self.model,
                    data=validated.model_dump(),
                    validated_model=validated,
                    prompt_preview=prompt,
                    attempts=attempt,
                    elapsed_ms=elapsed_ms,
                    raw_responses=raw_responses,
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)
                if attempt > self.max_retries:
                    break
                current_prompt = build_repair_prompt(
                    document_type=document_type,
                    raw_output=raw_output,
                    validation_errors=last_error,
                )

        raise SchemaValidationFailedError(
            f"Output failed Pydantic {schema_cls.__name__} validation after "
            f"{self.max_retries + 1} attempt(s): {last_error}"
        )
