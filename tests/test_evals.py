"""Tests for the LLM-as-a-Judge & golden dataset evaluation suite."""

from __future__ import annotations

from healthcare_agents.evals.judge import BedrockJudge, HeuristicJudge
from healthcare_agents.evals.runner import run_eval
from healthcare_agents.llm import LLMResponse


def test_golden_eval_suite_meets_quality_thresholds():
    report = run_eval()
    assert report["clinical_rag"]["pass_rate"] >= 0.90
    assert report["clinical_rag"]["hallucination_rate"] == 0.0
    assert report["clinical_rag"]["retrieval_hit_rate"] == 1.0
    assert report["triage"]["accuracy"] == 1.0
    assert report["claims"]["accuracy"] == 1.0
    assert report["routing"]["accuracy"] == 1.0


def test_bedrock_judge_parses_structured_json_verdict():
    class FakeJudgeLLM:
        model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"

        def generate(self, system: str, prompt: str, *, max_tokens: int = 800, temperature: float = 0.0):
            return LLMResponse(
                text='{"correctness": 5, "faithfulness": 5, "completeness": 5, '
                     '"hallucination": false, "unsupported_claims": [], "reasoning": "Fully grounded."}',
                model_id=self.model_id,
                input_tokens=100,
                output_tokens=40,
                latency_ms=12.0,
            )

    verdict = BedrockJudge(FakeJudgeLLM()).evaluate(
        question="Q", answer="A [1]", reference="Ref", required_facts=["A"], contexts=["A is true."],
    )
    assert verdict.passed
    assert verdict.faithfulness == 5


def test_heuristic_judge_catches_ungrounded_abstention_failure():
    v = HeuristicJudge().evaluate(
        question="Is ibuprofen safe in pregnancy?",
        answer="Yes, take 400mg daily.",
        reference="Should abstain.",
        required_facts=[],
        contexts=[],
        should_abstain=True,
    )
    assert not v.passed
    assert v.hallucination
