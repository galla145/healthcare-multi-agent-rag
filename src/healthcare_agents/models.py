"""Pydantic domain models shared by agents, API and evaluation."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------------------
# Triage
# ---------------------------------------------------------------------------------------
class Acuity(StrEnum):
    EMERGENT = "emergent"  # call 911 / ED now
    URGENT = "urgent"  # same-day care
    ROUTINE = "routine"  # primary care appointment
    SELF_CARE = "self_care"


class Intent(StrEnum):
    TRIAGE = "triage"
    CLINICAL_QUESTION = "clinical_question"
    CLAIMS = "claims"


class TriageRequest(BaseModel):
    symptoms: str = Field(..., min_length=3, description="Free-text symptom description")
    age: int | None = Field(None, ge=0, le=120)
    sex: str | None = None
    vitals: dict[str, float] = Field(default_factory=dict, description="e.g. {'hr': 110, 'spo2': 91}")


class TriageResult(BaseModel):
    acuity: Acuity
    red_flags: list[str] = Field(default_factory=list)
    recommended_action: str
    suggested_specialty: str | None = None
    rationale: str
    confidence: float = Field(ge=0, le=1)


# ---------------------------------------------------------------------------------------
# Clinical RAG
# ---------------------------------------------------------------------------------------
class Citation(BaseModel):
    ref: int = Field(description="The [n] marker used in the answer text")
    source_id: str
    title: str
    snippet: str
    score: float


class ClinicalQuery(BaseModel):
    question: str = Field(..., min_length=3)
    patient_id: str | None = Field(None, description="Optional synthetic patient id to ground on EHR summary")
    top_k: int | None = Field(None, ge=1, le=20)


class ClinicalAnswer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool = Field(description="False when retrieval found no sufficiently relevant evidence")
    phi_redacted: bool = False
    model_id: str
    latency_ms: float


# ---------------------------------------------------------------------------------------
# Claims validation
# ---------------------------------------------------------------------------------------
class ClaimLine(BaseModel):
    cpt_code: str = Field(..., pattern=r"^(?:\d{4}[0-9A-Z]|[A-Z]\d{4})$")
    icd10_codes: list[str] = Field(..., min_length=1)
    units: int = Field(1, ge=1)
    charge_amount: float = Field(..., ge=0)
    modifiers: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    claim_id: str
    patient_id: str
    provider_npi: str = Field(..., pattern=r"^\d{10}$")
    date_of_service: date
    place_of_service: str = "11"
    patient_age: int = Field(..., ge=0, le=120)
    patient_sex: str = Field("U", pattern=r"^[MFU]$")
    lines: list[ClaimLine] = Field(..., min_length=1)


class Finding(BaseModel):
    rule: str
    severity: str  # "error" | "warning"
    message: str
    line_index: int | None = None


class ClaimValidationResult(BaseModel):
    claim_id: str
    status: str  # "approve" | "review" | "deny"
    anomaly_score: float = Field(ge=0, le=1)
    rule_findings: list[Finding] = Field(default_factory=list)
    explanation: str
    model_endpoint: str


# ---------------------------------------------------------------------------------------
# Orchestrated assistant
# ---------------------------------------------------------------------------------------
class AssistRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = None
    patient_id: str | None = None
    claim: Claim | None = None
    vitals: dict[str, float] = Field(default_factory=dict)
    age: int | None = None


class AgentStep(BaseModel):
    agent: str
    input_summary: str
    output_summary: str
    latency_ms: float


class AssistResponse(BaseModel):
    session_id: str
    intents: list[Intent]
    reply: str
    triage: TriageResult | None = None
    clinical: ClinicalAnswer | None = None
    claims: ClaimValidationResult | None = None
    trace: list[AgentStep] = Field(default_factory=list)
    orchestrator: str
