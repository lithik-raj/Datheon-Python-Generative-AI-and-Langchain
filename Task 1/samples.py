"""Built-in complex unstructured sample documents for Invoice and Resume testing."""

SAMPLE_INVOICE_TEXT = """ACME INFRASTRUCTURE & CLOUD SERVICES LLC
742 Evergreen Terrace, Suite 900, Austin, TX 78701 | Tel: +1 (512) 555-0194
Email: ar@acmecloud.io | Tax ID / EIN: 74-8829103
----------------------------------------------------------------------
TAX INVOICE # INV-2026-0891
PO Reference: PO-NTX-4412
Issued On: March 14, 2026          Payment Due: April 13, 2026
Currency: USD                      Terms: Net 30 Days

BILLED TO:
NexaTech Analytics Corp.
Attn: Priya Nair (VP Finance)
221B Baker Industrial Park, Seattle, WA 98101
ap@nexatech.ai | VAT/Tax ID: WA-991204

SUMMARY OF CHARGES:
1. Managed Kubernetes Cluster (Production, 3 Nodes)
   Qty: 3   Unit Rate: $1,250.00   Tax: 8.25%   Line Total: $3,750.00
2. LLM Inference Gateway - Dedicated GPU Quota (40M tokens)
   Qty: 2   Unit Rate: $640.00     Tax: 8.25%   Line Total: $1,280.00
3. Security & SOC2 Compliance Audit Package
   Qty: 1   Unit Rate: $950.00     Tax: 0%      Line Total: $950.00

Subtotal: $5,980.00
Enterprise Loyalty Discount: -$250.00
Estimated Sales Tax: $414.98
Expedited Hardware Token Shipping: $35.00
======================================================================
TOTAL AMOUNT DUE: $6,179.98
======================================================================
Remittance: ACH Routing 021000021 / Account 8840192231 (Silicon Valley Commercial Bank)
Notes: Please quote INV-2026-0891 on wire reference. Late fee 1.5% monthly after due date.
"""

SAMPLE_RESUME_TEXT = """ANANYA SHARMA
Senior Applied AI & Python Engineer
Bengaluru, Karnataka, India | +91 98201 44519 | ananya.sharma.ai@example.com
Links: https://github.com/ananyasharma-ai | https://linkedin.com/in/ananyasharma-ml

PROFESSIONAL PROFILE
Applied GenAI and backend engineer with 4.5 years of experience architecting production RAG pipelines,
structured LLM extraction systems, and low-latency FastAPI services. Passionate about reliable AI
tooling, strict schema validation, and MLOps observability.

CORE COMPETENCIES
Technical: Python, FastAPI, Pydantic, LangChain, Google Gemini API, OpenAI API, PostgreSQL, Docker,
           Kubernetes, Redis, PyTorch, HuggingFace Transformers, GitHub Actions
Soft Skills: Cross-functional Technical Leadership, Architecture Reviews, Mentoring
Languages: English (Fluent), Hindi (Native), Kannada (Conversational)

EXPERIENCE
Lead GenAI Engineer | Veridian Data Systems | Bengaluru, India | May 2024 - Present
- Designed a Pydantic-enforced Gemini & OpenAI extraction pipeline processing 45,000+ vendor invoices/month at 99.2% schema compliance.
- Reduced LLM inference cost by 38% via prompt compression, semantic caching in Redis, and model routing.
- Mentored a team of 4 junior Python engineers through weekly code and system design reviews.

Machine Learning Engineer | CloudPulse Analytics | Hyderabad, India | Jul 2022 - Apr 2024
- Built FastAPI microservices for asynchronous PDF ingestion, OCR post-processing, and vector indexing.
- Implemented automated evaluation suites measuring JSON extraction precision and recall across 1,200 test docs.

Software Engineer Intern | Datheon Labs | Remote | Jan 2022 - Jun 2022
- Prototyped parameterized prompt templates and few-shot evaluators in Python 3 for resume screening.

EDUCATION
B.E. in Computer Science and Engineering | RV College of Engineering, Bengaluru | 2022 | CGPA: 9.12 / 10

SELECTED PROJECTS
1. StrictJSON Extractor (https://github.com/ananyasharma-ai/strictjson)
   Open-source validation wrapper around Gemini & OpenAI with automatic error-guided retry loops.
   Stack: Python, Pydantic v2, FastAPI, Google Generative AI SDK

2. FinDoc Auditor
   Multi-currency invoice reconciliation engine detecting line-item math mismatches.
   Stack: Python, pypdf, PostgreSQL, Docker

CERTIFICATIONS
- Google Cloud Certified Professional Machine Learning Engineer
- DeepLearning.AI Generative AI with Large Language Models
"""

SAMPLES = {
    "invoice": SAMPLE_INVOICE_TEXT,
    "resume": SAMPLE_RESUME_TEXT,
}
