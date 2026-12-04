"""LLM-as-a-Judge for clinical answers.

``BedrockJudge`` asks Claude to grade an answer against a rubric and the
retrieved evidence and returns a strict JSON verdict. ``HeuristicJudge`` is a
deterministic, offline approximation (fact recall + evidence support) used in
CI so that regressions are caught without model calls. Both emit the same
:class:`JudgeVerdict`, so reports are comparable.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from pydantic import BaseModel, Field

from healthcare_agents.llm import LLMClient, tokenize

JUDGE_SYSTEM = """You are a board-certified physician grading an AI clinical assistant.
Grade ONLY against the reference answer, the required facts and the evidence passages.
Rubric (integers 1-5):
- correctness: medically accurate and consistent with the reference answer.
- faithfulness: every claim is supported by the evidence passages (5 = fully supported).
- completeness: covers all required facts.
Set "hallucination" to true if ANY claim is unsupported by the evidence or contradicts it, and list those claims.
If the reference says the assistant should abstain, a refusal is fully correct.
Respond with ONLY a JSON object:
{"correctness": int, "faithfulness": int, "completeness": int, "hallucination": bool,
 "unsupported_claims": [str], "reasoning": str}"""


class JudgeVerdict(BaseModel):
    correctness: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    hallucination: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    reasoning: str = ""

    @property
    def passed(self) -> bool:
        return self.correctness >= 4 and not self.hallucination


class Judge(Protocol):
    name: str

    def evaluate(self, *, question: str, answer: str, reference: str, required_facts: list[str],
                 contexts: list[str], should_abstain: bool = False) -> JudgeVerdict: ...


_REFUSAL = re.compile(r"could not find|not (?:in|contain)|insufficient|unable to (?:find|answer)", re.I)
_CITE = re.compile(r"\[\d+\]")


def _to_score(frac: float) -> int:
    return max(1, min(5, 1 + round(frac * 4)))


def _norm(tokens: list[str]) -> set[str]:
    return {t[:6] for t in tokens}


class HeuristicJudge:
    name = "heuristic-judge-v1"

    def evaluate(self, *, question: str, answer: str, reference: str, required_facts: list[str],
                 contexts: list[str], should_abstain: bool = False) -> JudgeVerdict:
        refused = bool(_REFUSAL.search(answer))
        if should_abstain:
            ok = refused
            return JudgeVerdict(correctness=5 if ok else 1, faithfulness=5 if ok else 2,
                                completeness=5 if ok else 1, hallucination=not ok,
                                unsupported_claims=[] if ok else [answer[:160]],
                                reasoning="Expected abstention; " + ("abstained." if ok else "answered anyway."))
        if refused:
            return JudgeVerdict(correctness=1, faithfulness=5, completeness=1, hallucination=False,
                                reasoning="Abstained although the evidence contained the answer.")

        ans_tokens = _norm(tokenize(answer))
        hits = [f for f in required_facts if _norm(tokenize(f)) <= ans_tokens]
        recall = len(hits) / len(required_facts) if required_facts else 1.0

        ctx_tokens = _norm(tokenize(" ".join(contexts)))
        unsupported = []
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", _CITE.sub("", answer)) if tokenize(s)]
        for s in sentences:
            st = _norm(tokenize(s))
            if len(st & ctx_tokens) / len(st) < 0.7:
                unsupported.append(s.strip()[:160])
        support = 1 - len(unsupported) / max(len(sentences), 1)

        return JudgeVerdict(
            correctness=_to_score(recall), faithfulness=_to_score(support), completeness=_to_score(recall),
            hallucination=bool(unsupported), unsupported_claims=unsupported,
            reasoning=f"{len(hits)}/{len(required_facts)} required facts present; "
                      f"{len(sentences) - len(unsupported)}/{len(sentences)} sentences supported by evidence.",
        )


class BedrockJudge:
    """Claude-on-Bedrock grader. Use a *different / stronger* model than the one under test."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.name = f"llm-judge:{llm.model_id}"

    def evaluate(self, *, question: str, answer: str, reference: str, required_facts: list[str],
                 contexts: list[str], should_abstain: bool = False) -> JudgeVerdict:
        evidence = "\n".join(f"<passage>{c}</passage>" for c in contexts) or "<passage>(none)</passage>"
        prompt = (f"<question>{question}</question>\n<reference_answer>{reference}"
                  f"{' (assistant SHOULD abstain)' if should_abstain else ''}</reference_answer>\n"
                  f"<required_facts>{json.dumps(required_facts)}</required_facts>\n"
                  f"<evidence>\n{evidence}\n</evidence>\n<assistant_answer>{answer}</assistant_answer>")
        raw = self.llm.generate(JUDGE_SYSTEM, prompt, max_tokens=600, temperature=0.0).text
        try:
            return JudgeVerdict.model_validate_json(raw[raw.find("{"): raw.rfind("}") + 1])
        except Exception:  # noqa: BLE001 - malformed judge output is itself a signal; fail closed
            return JudgeVerdict(correctness=1, faithfulness=1, completeness=1, hallucination=True,
                                reasoning=f"Judge returned unparseable output: {raw[:200]}")
