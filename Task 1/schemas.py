"""Strict Pydantic v2 schemas for structured Invoice and Resume extraction."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class PartyDetails(BaseModel):
    """Organization or individual involved in an invoice."""

    name: str = Field(..., min_length=1, description="Full legal or business name.")
    address: Optional[str] = Field(None, description="Mailing or billing address.")
    email: Optional[str] = Field(None, description="Contact email address.")
    phone: Optional[str] = Field(None, description="Contact phone number.")
    tax_id: Optional[str] = Field(None, description="VAT, GST, EIN, or tax registration ID.")


class InvoiceLineItem(BaseModel):
    """Single billed line item on an invoice."""

    description: str = Field(..., min_length=1, description="Item or service description.")
    quantity: float = Field(..., gt=0, description="Quantity billed (must be > 0).")
    unit_price: float = Field(..., ge=0, description="Price per unit in invoice currency.")
    tax_rate_percent: Optional[float] = Field(
        None, ge=0, le=100, description="Optional item-level tax rate percentage."
    )
    line_total: float = Field(..., ge=0, description="Total amount for this line item.")

    @model_validator(mode="after")
    def validate_line_total_consistency(self) -> "InvoiceLineItem":
        expected = round(self.quantity * self.unit_price, 2)
        if self.line_total == 0 and expected > 0:
            self.line_total = expected
        return self


class InvoiceSchema(BaseModel):
    """Strictly validated schema for unstructured invoice extraction."""

    document_type: Literal["invoice"] = Field("invoice", description="Always 'invoice'.")
    invoice_number: str = Field(..., min_length=1, description="Unique invoice identifier.")
    purchase_order_number: Optional[str] = Field(None, description="Associated PO number, if any.")
    issue_date: str = Field(..., min_length=1, description="Invoice issue date (ISO YYYY-MM-DD preferred).")
    due_date: Optional[str] = Field(None, description="Payment due date (ISO YYYY-MM-DD preferred).")
    currency: str = Field("USD", min_length=3, max_length=3, description="3-letter ISO currency code.")
    vendor: PartyDetails = Field(..., description="Seller / issuer details.")
    bill_to: PartyDetails = Field(..., description="Buyer / client details.")
    line_items: list[InvoiceLineItem] = Field(..., min_length=1, description="Extracted line items.")
    subtotal: float = Field(..., ge=0, description="Subtotal before tax and discount.")
    discount_amount: float = Field(0.0, ge=0, description="Total discount applied.")
    tax_amount: float = Field(0.0, ge=0, description="Total tax amount.")
    shipping_amount: float = Field(0.0, ge=0, description="Shipping or handling charges.")
    total_amount: float = Field(..., ge=0, description="Final payable invoice total.")
    payment_terms: Optional[str] = Field(None, description="Payment terms, e.g., Net 30.")
    payment_instructions: Optional[str] = Field(None, description="Bank, UPI, IBAN, or remittance details.")
    notes: Optional[str] = Field(None, description="Additional remarks or footnotes.")

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError("currency must be a 3-letter ISO 4217 code such as USD, EUR, or INR")
        return cleaned

    @model_validator(mode="after")
    def validate_totals_non_contradictory(self) -> "InvoiceSchema":
        computed_items_sum = round(sum(item.line_total for item in self.line_items), 2)
        if self.subtotal == 0 and computed_items_sum > 0:
            self.subtotal = computed_items_sum
        if self.total_amount < 0:
            raise ValueError("total_amount cannot be negative")
        return self


class WorkExperience(BaseModel):
    """Single employment or internship record from a resume."""

    company: str = Field(..., min_length=1, description="Employer or organization name.")
    role: str = Field(..., min_length=1, description="Job title or position held.")
    location: Optional[str] = Field(None, description="City, country, or Remote.")
    start_date: str = Field(..., min_length=1, description="Start month/year, e.g., 2022-06.")
    end_date: str = Field(..., min_length=1, description="End month/year or 'Present'.")
    highlights: list[str] = Field(
        default_factory=list, description="Key responsibilities and measurable achievements."
    )


class EducationEntry(BaseModel):
    """Academic qualification entry from a resume."""

    institution: str = Field(..., min_length=1, description="School, college, or university name.")
    degree: str = Field(..., min_length=1, description="Degree or diploma name.")
    field_of_study: Optional[str] = Field(None, description="Major or specialization.")
    graduation_year: Optional[str] = Field(None, description="Graduation year or expected year.")
    grade_or_gpa: Optional[str] = Field(None, description="GPA, CGPA, or percentage if listed.")


class ProjectEntry(BaseModel):
    """Notable project extracted from a resume."""

    name: str = Field(..., min_length=1, description="Project title.")
    description: str = Field(..., min_length=1, description="Concise summary of what was built.")
    technologies: list[str] = Field(default_factory=list, description="Tools, frameworks, or languages used.")
    url: Optional[str] = Field(None, description="Repository or live demo URL if present.")


class SkillsProfile(BaseModel):
    """Categorized skills extracted from a resume."""

    technical: list[str] = Field(default_factory=list, description="Programming languages, frameworks, tools.")
    soft: list[str] = Field(default_factory=list, description="Communication, leadership, collaboration skills.")
    languages: list[str] = Field(default_factory=list, description="Spoken/written human languages.")


class ResumeSchema(BaseModel):
    """Strictly validated schema for unstructured resume/CV extraction."""

    document_type: Literal["resume"] = Field("resume", description="Always 'resume'.")
    full_name: str = Field(..., min_length=1, description="Candidate's full name.")
    headline: Optional[str] = Field(None, description="Target role or professional title.")
    email: Optional[str] = Field(None, description="Candidate email address.")
    phone: Optional[str] = Field(None, description="Candidate phone number.")
    location: Optional[str] = Field(None, description="City/state/country.")
    links: list[str] = Field(default_factory=list, description="LinkedIn, GitHub, portfolio URLs.")
    summary: Optional[str] = Field(None, description="Brief professional summary.")
    total_experience_years: Optional[float] = Field(
        None, ge=0, le=70, description="Estimated total years of professional experience."
    )
    skills: SkillsProfile = Field(default_factory=SkillsProfile, description="Categorized skills.")
    experience: list[WorkExperience] = Field(default_factory=list, description="Chronological work history.")
    education: list[EducationEntry] = Field(default_factory=list, description="Academic qualifications.")
    projects: list[ProjectEntry] = Field(default_factory=list, description="Key projects.")
    certifications: list[str] = Field(default_factory=list, description="Professional certifications.")

    @field_validator("links", "certifications", mode="before")
    @classmethod
    def coerce_null_list(cls, value: object) -> object:
        return [] if value is None else value


DOCUMENT_SCHEMAS = {
    "invoice": InvoiceSchema,
    "resume": ResumeSchema,
}
