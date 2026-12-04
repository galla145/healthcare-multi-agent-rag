"""Claims Validation agent: deterministic coding edits + SageMaker anomaly score + LLM explanation."""

from __future__ import annotations

import json
import time

from healthcare_agents.anomaly.features import FEATURE_NAMES, featurize
from healthcare_agents.anomaly.rules import run_rules
from healthcare_agents.anomaly.scorer import AnomalyScorer, LocalAnomalyScorer, get_scorer
from healthcare_agents.config import get_settings
from healthcare_agents.llm import LLMClient, get_llm
from healthcare_agents.models import Claim, ClaimValidationResult
from healthcare_agents.security.audit import audit

EXPLAIN_SYSTEM = """You are a medical-billing compliance analyst. Given rule findings and an anomaly score
for a claim, write a 2-4 sentence explanation for a human reviewer. Do not include patient identifiers.
Do not change the decision."""


class ClaimsValidationAgent:
    name = "claims_validation_agent"

    def __init__(self, scorer: AnomalyScorer | None = None, llm: LLMClient | None = None) -> None:
        self.settings = get_settings()
        self.scorer = scorer or get_scorer()
        self.llm = llm or get_llm("fast")

    def _score(self, claim: Claim) -> tuple[float, str]:
        feats = featurize(claim)
        try:
            return float(self.scorer.score(feats)[0]), self.scorer.endpoint
        except Exception:  # noqa: BLE001 - endpoint outage must not block adjudication
            fallback = LocalAnomalyScorer()
            return float(fallback.score(feats)[0]), f"{fallback.endpoint} (fallback)"

    @staticmethod
    def decide(score: float, n_errors: int, n_warnings: int, threshold: float) -> str:
        if n_errors >= 2 or (n_errors and score >= threshold):
            return "deny"
        if n_errors or n_warnings or score >= threshold:
            return "review"
        return "approve"

    def run(self, claim: Claim, session_id: str | None = None) -> ClaimValidationResult:
        t0 = time.perf_counter()
        findings = run_rules(claim)
        score, endpoint = self._score(claim)
        n_err = sum(f.severity == "error" for f in findings)
        n_warn = len(findings) - n_err
        status = self.decide(score, n_err, n_warn, self.settings.anomaly_threshold)

        features = dict(zip(FEATURE_NAMES, featurize(claim).round(3).tolist(), strict=True))
        explanation = (
            f"Decision: {status.upper()}. Anomaly score {score:.2f} "
            f"(threshold {self.settings.anomaly_threshold:.2f}). "
            + (f"{n_err} error(s) and {n_warn} warning(s): " + "; ".join(f.message for f in findings[:4])
               if findings else "No coding-rule violations found.")
        )
        if self.settings.is_aws and findings:
            try:
                payload = {"status": status, "anomaly_score": score,
                           "findings": [f.model_dump() for f in findings], "features": features}
                explanation = self.llm.generate(EXPLAIN_SYSTEM, json.dumps(payload), max_tokens=250).text
            except Exception:  # noqa: BLE001
                pass

        result = ClaimValidationResult(claim_id=claim.claim_id, status=status, anomaly_score=round(score, 4),
                                       rule_findings=findings, explanation=explanation, model_endpoint=endpoint)
        audit("claims.validate", session_id=session_id, input_obj=claim.claim_id, output_obj=status,
              anomaly_score=score, n_findings=len(findings), latency_ms=round((time.perf_counter() - t0) * 1000, 2))
        return result
