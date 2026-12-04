"""Multi-agent orchestration.

Two interchangeable supervisors coordinate the three specialist agents:

* :class:`StrandsSupervisor` — a **Strands Agents** supervisor running Claude on
  Amazon Bedrock. The specialists are exposed to it as tools ("agents as
  tools" pattern); the model decides which to call, in which order, and writes
  the final reply. This is what runs inside **Bedrock AgentCore Runtime**.
* :class:`LocalSupervisor` — a deterministic intent router used offline, in CI
  and as a fallback if Bedrock is unavailable.

Both return the same :class:`AssistResponse`, so the API, AgentCore entrypoint
and evaluation suite are agnostic to which one is active.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from healthcare_agents.agents.claims import ClaimsValidationAgent
from healthcare_agents.agents.clinical import ClinicalRAGAgent
from healthcare_agents.agents.triage import TriageAgent
from healthcare_agents.config import get_settings
from healthcare_agents.models import (
    Acuity,
    AgentStep,
    AssistRequest,
    AssistResponse,
    Claim,
    ClinicalQuery,
    Intent,
    TriageRequest,
)
from healthcare_agents.security.audit import audit
from healthcare_agents.security.phi import redact_phi

SUPERVISOR_PROMPT = """You are the supervisor of a healthcare assistant team. You never answer clinical
questions from memory. Delegate to the specialist tools:
- triage_patient: symptoms, urgency, "should I go to the ER" questions.
- search_clinical_knowledge: questions about guidelines, treatments, dosing, or a patient's EHR summary.
- validate_claim: billing, coding, CPT/ICD, or claim adjudication questions (requires a claim).
Call every tool that is relevant (a message may need several). If triage returns "emergent",
lead your reply with the emergency instruction. Keep the final reply under 150 words and
preserve source citations like [1] from the clinical tool."""

_TRIAGE_PAT = re.compile(
    r"\b(pain|ache|fever|vomit|dizz|bleed|breath|cough|rash|symptom|hurt|swollen|swelling|nause|numb|"
    r"faint|er\b|emergency|urgent|should i (go|see)|chest|headache|injur)", re.I)
_EXPERIENCING_PAT = re.compile(
    r"\b(i|i'm|im|my|me|he|she|his|her|son|daughter|husband|wife|mom|dad|presents|presenting|"
    r"having|has had|has been|since|started)\b", re.I)
_CLAIMS_PAT = re.compile(r"\b(claim|billing|bill|cpt|icd|code|coding|reimburs|denial|payer|modifier)\b", re.I)
_CLINICAL_PAT = re.compile(
    r"\b(guideline|treat|treatment|dose|dosing|first[- ]line|manage|management|therapy|recommend|"
    r"target|screen|diagnos|criteria|medication|summary|history|ehr|discharge|what is|how should)\b", re.I)


def classify_intents(req: AssistRequest) -> list[Intent]:
    msg = req.message
    intents: list[Intent] = []
    if req.claim is not None or _CLAIMS_PAT.search(msg):
        intents.append(Intent.CLAIMS)
    # Triage only when someone is *experiencing* symptoms, not asking about them in the abstract.
    if req.vitals or (_TRIAGE_PAT.search(msg) and _EXPERIENCING_PAT.search(msg)):
        intents.append(Intent.TRIAGE)
    if _CLINICAL_PAT.search(msg) or req.patient_id or not intents:
        intents.append(Intent.CLINICAL_QUESTION)
    return intents


class _Specialists:
    def __init__(self) -> None:
        self.triage = TriageAgent()
        self.clinical = ClinicalRAGAgent()
        self.claims = ClaimsValidationAgent()


_specialists: _Specialists | None = None


def specialists() -> _Specialists:
    global _specialists
    if _specialists is None:
        _specialists = _Specialists()
    return _specialists


def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, round((time.perf_counter() - t0) * 1000, 2)


def compose_reply(resp: AssistResponse) -> str:
    parts: list[str] = []
    if resp.triage:
        t = resp.triage
        lead = "⚠️ " if t.acuity == Acuity.EMERGENT else ""
        parts.append(f"{lead}Triage: {t.acuity.value.upper()} — {t.recommended_action}"
                     + (f" Red flags: {', '.join(t.red_flags)}." if t.red_flags else ""))
    if resp.clinical:
        parts.append(f"Clinical guidance: {resp.clinical.answer}")
    if resp.claims:
        parts.append(f"Claim {resp.claims.claim_id}: {resp.claims.explanation}")
    parts.append("This assistant supports, and does not replace, clinical judgment.")
    return "\n\n".join(parts)


class LocalSupervisor:
    name = "local-router"

    def run(self, req: AssistRequest) -> AssistResponse:
        sid = req.session_id or str(uuid.uuid4())
        sp = specialists()
        intents = classify_intents(req)
        resp = AssistResponse(session_id=sid, intents=intents, reply="", orchestrator=self.name)
        safe_msg = redact_phi(req.message).text

        if Intent.TRIAGE in intents:
            treq = TriageRequest(symptoms=req.message, age=req.age, vitals=req.vitals)
            resp.triage, ms = _timed(lambda: sp.triage.run(treq, sid))
            resp.trace.append(AgentStep(agent=sp.triage.name, input_summary=safe_msg[:120],
                                        output_summary=f"acuity={resp.triage.acuity.value}", latency_ms=ms))
        if Intent.CLINICAL_QUESTION in intents:
            q = ClinicalQuery(question=req.message, patient_id=req.patient_id)
            resp.clinical, ms = _timed(lambda: sp.clinical.run(q, sid))
            resp.trace.append(AgentStep(agent=sp.clinical.name, input_summary=safe_msg[:120],
                                        output_summary=f"grounded={resp.clinical.grounded}, "
                                                       f"citations={len(resp.clinical.citations)}", latency_ms=ms))
        if Intent.CLAIMS in intents:
            if req.claim is None:
                resp.trace.append(AgentStep(agent="claims_validation_agent", input_summary=safe_msg[:120],
                                            output_summary="skipped: no claim payload", latency_ms=0))
            else:
                claim = req.claim
                resp.claims, ms = _timed(lambda: sp.claims.run(claim, sid))
                resp.trace.append(AgentStep(agent=sp.claims.name, input_summary=claim.claim_id,
                                            output_summary=f"status={resp.claims.status}, "
                                                           f"score={resp.claims.anomaly_score}", latency_ms=ms))
        resp.reply = compose_reply(resp)
        audit("supervisor.assist", session_id=sid, input_obj=safe_msg, output_obj=resp.reply,
              orchestrator=self.name, intents=[i.value for i in intents])
        return resp


class StrandsSupervisor:
    """Strands Agents supervisor ("agents as tools") on Claude via Amazon Bedrock."""

    name = "strands-supervisor"

    def __init__(self, model: Any | None = None) -> None:
        from strands.models import BedrockModel

        s = get_settings()
        self._model = model or BedrockModel(model_id=s.llm_model_id, region_name=s.aws_region,
                                            temperature=0.0, max_tokens=1024)

    def _build_agent(self, req: AssistRequest, resp: AssistResponse):
        from strands import Agent, tool

        sp = specialists()
        sid = resp.session_id

        @tool
        def triage_patient(symptoms: str, age: int | None = None) -> str:
            """Assess urgency of the patient's symptoms and return acuity, red flags and next action.

            Args:
                symptoms: The patient's symptom description.
                age: Patient age in years, if known.
            """
            treq = TriageRequest(symptoms=symptoms, age=age or req.age, vitals=req.vitals)
            resp.triage, ms = _timed(lambda: sp.triage.run(treq, sid))
            resp.intents.append(Intent.TRIAGE)
            resp.trace.append(AgentStep(agent=sp.triage.name, input_summary=redact_phi(symptoms).text[:120],
                                        output_summary=f"acuity={resp.triage.acuity.value}", latency_ms=ms))
            return resp.triage.model_dump_json()

        @tool
        def search_clinical_knowledge(question: str) -> str:
            """Answer a clinical question from approved guidelines and the scoped patient's EHR summary.

            Args:
                question: The clinical question to research.
            """
            q = ClinicalQuery(question=question, patient_id=req.patient_id)
            resp.clinical, ms = _timed(lambda: sp.clinical.run(q, sid))
            resp.intents.append(Intent.CLINICAL_QUESTION)
            resp.trace.append(AgentStep(agent=sp.clinical.name, input_summary=redact_phi(question).text[:120],
                                        output_summary=f"grounded={resp.clinical.grounded}", latency_ms=ms))
            return json.dumps({"answer": resp.clinical.answer, "grounded": resp.clinical.grounded,
                               "sources": [c.title for c in resp.clinical.citations]})

        @tool
        def validate_claim() -> str:
            """Validate the claim attached to this conversation for billing and coding anomalies."""
            if req.claim is None:
                return json.dumps({"error": "No claim attached to the request."})
            claim: Claim = req.claim
            resp.claims, ms = _timed(lambda: sp.claims.run(claim, sid))
            resp.intents.append(Intent.CLAIMS)
            resp.trace.append(AgentStep(agent=sp.claims.name, input_summary=claim.claim_id,
                                        output_summary=f"status={resp.claims.status}", latency_ms=ms))
            return resp.claims.model_dump_json()

        return Agent(
            name="healthcare_supervisor",
            model=self._model,
            system_prompt=SUPERVISOR_PROMPT,
            tools=[triage_patient, search_clinical_knowledge, validate_claim],
            callback_handler=None,
            trace_attributes={"session.id": sid, "app": "healthcare-agents"},
        )

    def run(self, req: AssistRequest) -> AssistResponse:
        sid = req.session_id or str(uuid.uuid4())
        resp = AssistResponse(session_id=sid, intents=[], reply="", orchestrator=self.name)
        agent = self._build_agent(req, resp)
        safe_msg = redact_phi(req.message).text
        context = " A claim is attached." if req.claim else ""
        result = agent(f"{safe_msg}{context}")
        resp.reply = str(result).strip() or compose_reply(resp)
        resp.intents = list(dict.fromkeys(resp.intents))
        audit("supervisor.assist", session_id=sid, input_obj=safe_msg, output_obj=resp.reply,
              orchestrator=self.name, intents=[i.value for i in resp.intents])
        return resp


class ResilientSupervisor:
    """Primary Strands supervisor with automatic fallback to the deterministic router."""

    def __init__(self, primary: Any, fallback: LocalSupervisor) -> None:
        self.primary, self.fallback = primary, fallback
        self.name = primary.name

    def run(self, req: AssistRequest) -> AssistResponse:
        try:
            return self.primary.run(req)
        except Exception as exc:  # noqa: BLE001
            audit("supervisor.fallback", session_id=req.session_id, error=type(exc).__name__)
            resp = self.fallback.run(req)
            resp.orchestrator = f"{self.fallback.name} (fallback from {self.primary.name})"
            return resp


def get_supervisor():
    s = get_settings()
    use_strands = s.orchestrator == "strands" or (s.orchestrator == "auto" and s.is_aws)
    if use_strands:
        return ResilientSupervisor(StrandsSupervisor(), LocalSupervisor())
    return LocalSupervisor()
