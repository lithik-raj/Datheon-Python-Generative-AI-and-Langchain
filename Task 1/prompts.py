"""Parameterized prompt templates and few-shot examples for structured JSON extraction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from schemas import DOCUMENT_SCHEMAS

DocumentType = Literal["invoice", "resume"]


FEW_SHOT_EXAMPLES: dict[DocumentType, list[dict[str, str]]] = {
    "invoice": [
        {
            "input": (
                "INVOICE #INV-2025-104 | Date: 12 Jan 2025 | Due: 11 Feb 2025\n"
                "From: Meridian Cloud Labs, 420 Market St, San Francisco, CA | billing@meridianlabs.io | Tax ID: US-94-33219\n"
                "Bill To: Northstar Retail Pvt Ltd, Bengaluru, India | accounts@northstar.in\n"
                "Items:\n"
                "1) API Gateway Enterprise Plan (Qty 2 x $450.00) = $900.00\n"
                "2) Onboarding Support (Qty 5 hrs x $120.00) = $600.00\n"
                "Subtotal: $1,500.00 | Discount: $100.00 | Tax (10%): $140.00 | Total Due: $1,540.00\n"
                "Terms: Net 30. Wire to Routing 121000358."
            ),
            "output": json.dumps(
                {
                    "document_type": "invoice",
                    "invoice_number": "INV-2025-104",
                    "purchase_order_number": None,
                    "issue_date": "2025-01-12",
                    "due_date": "2025-02-11",
                    "currency": "USD",
                    "vendor": {
                        "name": "Meridian Cloud Labs",
                        "address": "420 Market St, San Francisco, CA",
                        "email": "billing@meridianlabs.io",
                        "phone": None,
                        "tax_id": "US-94-33219",
                    },
                    "bill_to": {
                        "name": "Northstar Retail Pvt Ltd",
                        "address": "Bengaluru, India",
                        "email": "accounts@northstar.in",
                        "phone": None,
                        "tax_id": None,
                    },
                    "line_items": [
                        {
                            "description": "API Gateway Enterprise Plan",
                            "quantity": 2,
                            "unit_price": 450.0,
                            "tax_rate_percent": None,
                            "line_total": 900.0,
                        },
                        {
                            "description": "Onboarding Support",
                            "quantity": 5,
                            "unit_price": 120.0,
                            "tax_rate_percent": None,
                            "line_total": 600.0,
                        },
                    ],
                    "subtotal": 1500.0,
                    "discount_amount": 100.0,
                    "tax_amount": 140.0,
                    "shipping_amount": 0.0,
                    "total_amount": 1540.0,
                    "payment_terms": "Net 30",
                    "payment_instructions": "Wire to Routing 121000358",
                    "notes": None,
                },
                indent=2,
            ),
        }
    ],
    "resume": [
        {
            "input": (
                "Rohan Kulkarni | rohan.k@example.com | +91-9876543210 | Pune, India\n"
                "github.com/rohank | linkedin.com/in/rohankulkarni\n"
                "SUMMARY: Backend engineer with 3 years building Python microservices and LLM pipelines.\n"
                "EXPERIENCE:\n"
                "- Software Engineer, FinStack Technologies (Jul 2023 - Present, Pune): "
                "Built FastAPI document parser cutting manual review time by 60%. Deployed Redis queues.\n"
                "- Python Intern, WebCraft (Jan 2023 - Jun 2023): Automated ETL jobs in Pandas.\n"
                "EDUCATION: B.Tech in Computer Science, COEP Pune, 2023, CGPA 8.7/10\n"
                "SKILLS: Python, FastAPI, Pydantic, PostgreSQL, Docker, Team Mentoring\n"
                "CERTIFICATIONS: AWS Certified Developer - Associate"
            ),
            "output": json.dumps(
                {
                    "document_type": "resume",
                    "full_name": "Rohan Kulkarni",
                    "headline": "Backend Engineer",
                    "email": "rohan.k@example.com",
                    "phone": "+91-9876543210",
                    "location": "Pune, India",
                    "links": [
                        "github.com/rohank",
                        "linkedin.com/in/rohankulkarni",
                    ],
                    "summary": "Backend engineer with 3 years building Python microservices and LLM pipelines.",
                    "total_experience_years": 3.0,
                    "skills": {
                        "technical": ["Python", "FastAPI", "Pydantic", "PostgreSQL", "Docker", "Pandas", "Redis"],
                        "soft": ["Team Mentoring"],
                        "languages": [],
                    },
                    "experience": [
                        {
                            "company": "FinStack Technologies",
                            "role": "Software Engineer",
                            "location": "Pune",
                            "start_date": "2023-07",
                            "end_date": "Present",
                            "highlights": [
                                "Built FastAPI document parser cutting manual review time by 60%.",
                                "Deployed Redis queues.",
                            ],
                        },
                        {
                            "company": "WebCraft",
                            "role": "Python Intern",
                            "location": None,
                            "start_date": "2023-01",
                            "end_date": "2023-06",
                            "highlights": ["Automated ETL jobs in Pandas."],
                        },
                    ],
                    "education": [
                        {
                            "institution": "COEP Pune",
                            "degree": "B.Tech",
                            "field_of_study": "Computer Science",
                            "graduation_year": "2023",
                            "grade_or_gpa": "CGPA 8.7/10",
                        }
                    ],
                    "projects": [],
                    "certifications": ["AWS Certified Developer - Associate"],
                },
                indent=2,
            ),
        }
    ],
}


@dataclass(frozen=True)
class ParameterizedPromptTemplate:
    """Reusable, parameterized prompt template for structured document extraction."""

    template: str

    def format(self, **kwargs: str) -> str:
        return self.template.format(**kwargs)


EXTRACTION_PROMPT_TEMPLATE = ParameterizedPromptTemplate(
    template=(
        "You are a precision structured-data extraction engine.\n"
        "Task: Parse the unstructured {document_type} text below and return a SINGLE valid JSON object.\n\n"
        "STRICT OUTPUT RULES:\n"
        "1. Output ONLY raw JSON (no markdown fences, no commentary, no trailing text).\n"
        "2. Conform strictly to the target JSON Schema below, including required keys and data types.\n"
        "3. Use null for missing optional scalar fields and [] for missing list fields; never invent facts.\n"
        "4. Normalize dates to ISO format (YYYY-MM-DD or YYYY-MM) when possible.\n"
        "5. Numeric fields (quantities, prices, totals, years) must be plain numbers without currency symbols.\n"
        "{extra_instructions_block}\n"
        "TARGET JSON SCHEMA ({schema_name}):\n"
        "{schema_json}\n\n"
        "FEW-SHOT EXAMPLES:\n"
        "{few_shot_block}\n"
        "DOCUMENT TO EXTRACT ({document_type}):\n"
        "\"\"\"\n"
        "{document_text}\n"
        "\"\"\"\n\n"
        "Return ONLY the validated JSON object:"
    )
)


REPAIR_PROMPT_TEMPLATE = ParameterizedPromptTemplate(
    template=(
        "Your previous JSON output for the {document_type} failed strict Pydantic schema validation.\n\n"
        "VALIDATION ERRORS:\n"
        "{validation_errors}\n\n"
        "PREVIOUS OUTPUT:\n"
        "{raw_output}\n\n"
        "TARGET JSON SCHEMA ({schema_name}):\n"
        "{schema_json}\n\n"
        "Fix all schema errors and return ONLY a single corrected raw JSON object:"
    )
)


def _format_few_shot_examples(doc_type: DocumentType, include_examples: bool = True) -> str:
    if not include_examples:
        return "(Few-shot examples disabled for this run.)"

    examples = FEW_SHOT_EXAMPLES[doc_type]
    blocks: list[str] = []
    for idx, example in enumerate(examples, start=1):
        blocks.append(
            f"--- Example {idx} Input ---\n{example['input']}\n"
            f"--- Example {idx} JSON Output ---\n{example['output']}"
        )
    return "\n\n".join(blocks)


def build_extraction_prompt(
    document_type: DocumentType,
    document_text: str,
    *,
    include_few_shot: bool = True,
    custom_instructions: str = "",
) -> tuple[str, dict]:
    """Render the parameterized prompt template and return (prompt_text, json_schema_dict)."""
    if document_type not in DOCUMENT_SCHEMAS:
        raise ValueError(f"Unsupported document_type '{document_type}'. Choose 'invoice' or 'resume'.")

    schema_cls = DOCUMENT_SCHEMAS[document_type]
    schema_dict = schema_cls.model_json_schema()
    extra_block = (
        f"6. Additional user instructions: {custom_instructions.strip()}\n"
        if custom_instructions and custom_instructions.strip()
        else ""
    )

    prompt = EXTRACTION_PROMPT_TEMPLATE.format(
        document_type=document_type,
        schema_name=schema_cls.__name__,
        schema_json=json.dumps(schema_dict, indent=2),
        few_shot_block=_format_few_shot_examples(document_type, include_examples=include_few_shot),
        extra_instructions_block=extra_block,
        document_text=document_text.strip(),
    )
    return prompt, schema_dict


def build_repair_prompt(
    document_type: DocumentType,
    raw_output: str,
    validation_errors: str,
) -> str:
    """Render the validation-repair prompt when an initial LLM response fails Pydantic checks."""
    schema_cls = DOCUMENT_SCHEMAS[document_type]
    return REPAIR_PROMPT_TEMPLATE.format(
        document_type=document_type,
        validation_errors=validation_errors.strip(),
        raw_output=raw_output.strip(),
        schema_name=schema_cls.__name__,
        schema_json=json.dumps(schema_cls.model_json_schema(), indent=2),
    )
