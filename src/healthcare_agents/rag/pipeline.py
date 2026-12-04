"""HIPAA-aligned Retrieval-Augmented Generation pipeline.

    question ─► PHI redaction ─► retrieval (KB, patient-scoped) ─► relevance gate
             ─► grounded prompt (numbered sources) ─► Claude ─► citation check ─► answer

Design choices
--------------
* **Redact before egress** – the question is scrubbed of identifiers before it is
  embedded, logged or sent to the model.
* **Abstain when ungrounded** – if no chunk clears ``min_relevance_score`` the
  pipeline returns a refusal instead of letting the model answer from memory.
* **Cite or drop** – citation markers that point at non-existent sources are
  stripped and counted; the evaluation suite tracks this as a hallucination signal.
"""

from __future__ import annotations

import re
import time

from healthcare_agents.config import get_settings
from healthcare_agents.llm import LLMClient, get_llm
from healthcare_agents.models import Citation, ClinicalAnswer
from healthcare_agents.rag.retriever import RetrievedChunk, Retriever, get_retriever
from healthcare_agents.security.audit import audit
from healthcare_agents.security.phi import redact_phi

SYSTEM_PROMPT = """You are a clinical decision-support assistant used by licensed clinicians.
Rules:
1. Answer ONLY from the numbered sources provided. If they do not contain the answer, say so.
2. Cite every factual sentence with its source number in square brackets, e.g. [2].
3. Never invent dosages, codes or thresholds that are not in the sources.
4. Do not repeat identifiers such as names, MRNs or dates of birth.
5. Be concise (<= 6 sentences) and flag anything that requires urgent escalation."""

ABSTAIN = ("I could not find this in the approved clinical sources. "
           "Please consult the care team or a clinician.")

_CITE = re.compile(r"\[(\d+)\]")


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    sources = "\n".join(
        f'<source id="{i}" title="{c.title}">{c.text}</source>' for i, c in enumerate(chunks, start=1)
    )
    return f"<sources>\n{sources}\n</sources>\n<question>{question}</question>"


def validate_citations(answer: str, n_sources: int) -> tuple[str, int]:
    """Remove citation markers that reference unknown sources. Returns (clean_answer, n_invalid)."""
    invalid = 0

    def _fix(m: re.Match[str]) -> str:
        nonlocal invalid
        if 1 <= int(m.group(1)) <= n_sources:
            return m.group(0)
        invalid += 1
        return ""

    return _CITE.sub(_fix, answer).strip(), invalid


class ClinicalRAGPipeline:
    def __init__(self, retriever: Retriever | None = None, llm: LLMClient | None = None) -> None:
        self.settings = get_settings()
        self.retriever = retriever or get_retriever()
        self.llm = llm or get_llm("default")

    def answer(self, question: str, *, patient_id: str | None = None, top_k: int | None = None,
               session_id: str | None = None) -> ClinicalAnswer:
        t0 = time.perf_counter()
        red = redact_phi(question) if self.settings.redact_phi else None
        safe_q = red.text if red else question

        chunks = self.retriever.retrieve(safe_q, top_k=top_k or self.settings.retrieval_top_k,
                                         patient_id=patient_id)
        chunks = [c for c in chunks if c.score >= self.settings.min_relevance_score]

        if not chunks:
            answer, grounded, cited = ABSTAIN, False, []
            model_id = self.llm.model_id
        else:
            resp = self.llm.generate(SYSTEM_PROMPT, build_prompt(safe_q, chunks), max_tokens=700)
            answer, _invalid = validate_citations(resp.text, len(chunks))
            model_id = resp.model_id
            used = {int(i) for i in _CITE.findall(answer)}
            grounded = bool(used) and answer != ABSTAIN
            cited = [(i, chunks[i - 1]) for i in sorted(used)] if grounded else []

        # Output-side PHI scrub (defence in depth: EHR text may contain residual identifiers).
        if self.settings.redact_phi:
            answer = redact_phi(answer).text

        result = ClinicalAnswer(
            answer=answer,
            citations=[Citation(ref=i, source_id=c.chunk_id, title=c.title, snippet=c.text,
                                score=round(c.score, 4)) for i, c in cited],
            grounded=grounded,
            phi_redacted=bool(red and red.redacted),
            model_id=model_id,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
        audit("clinical_rag.answer", session_id=session_id, input_obj=safe_q, output_obj=result.answer,
              patient_scoped=bool(patient_id), n_citations=len(result.citations), grounded=grounded,
              phi_entities=red.entity_types if red else [])
        return result
