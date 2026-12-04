"""LLM abstraction: Claude on Amazon Bedrock (Converse API) or a local, deterministic twin."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from healthcare_agents.config import get_settings


@dataclass
class LLMResponse:
    text: str
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class LLMClient(Protocol):
    model_id: str

    def generate(self, system: str, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.0) -> LLMResponse: ...


# ---------------------------------------------------------------------------------------
# Amazon Bedrock (Claude) via the Converse API
# ---------------------------------------------------------------------------------------
class BedrockClaude:
    def __init__(self, model_id: str, region: str, guardrail_id: str | None = None,
                 guardrail_version: str = "DRAFT") -> None:
        import boto3
        from botocore.config import Config

        self.model_id = model_id
        self._client = boto3.client(
            "bedrock-runtime", region_name=region,
            config=Config(retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=120),
        )
        self._guardrail = (
            {"guardrailIdentifier": guardrail_id, "guardrailVersion": guardrail_version}
            if guardrail_id else None
        )

    def generate(self, system: str, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.0) -> LLMResponse:
        kwargs = {
            "modelId": self.model_id,
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        if self._guardrail:
            kwargs["guardrailConfig"] = self._guardrail
        t0 = time.perf_counter()
        resp = self._client.converse(**kwargs)
        latency = (time.perf_counter() - t0) * 1000
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        usage = resp.get("usage", {})
        return LLMResponse(text, self.model_id, usage.get("inputTokens", 0),
                           usage.get("outputTokens", 0), latency)


# ---------------------------------------------------------------------------------------
# Local deterministic model (offline dev, CI, reviewers without AWS)
# ---------------------------------------------------------------------------------------
_STOP = set(
    "a an the of to in on for and or is are was were be been with what which who how when why "
    "does do should can could would patient patients about from by at as it this that than".split()
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SOURCE_BLOCK = re.compile(r"<source id=\"(\d+)\"[^>]*>(.*?)</source>", re.S)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


class LocalExtractiveLLM:
    """Extractive, citation-preserving 'LLM' used when HC_MODE=local.

    It understands the prompt contract used by the RAG pipeline
    (``<source id="n">`` blocks + ``<question>``) and returns the most
    question-relevant sentences with ``[n]`` citations. It never invents text
    that is not in the sources, so it is a useful hallucination-free baseline
    for the evaluation harness.
    """

    model_id = "local-extractive-v1"

    def generate(self, system: str, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.0) -> LLMResponse:
        t0 = time.perf_counter()
        question = re.search(r"<question>(.*?)</question>", prompt, re.S)
        q_tokens = set(tokenize(question.group(1) if question else prompt))
        sources = _SOURCE_BLOCK.findall(prompt)
        # Answerability check: abstain unless the sources cover most of the question's content terms.
        src_stems = {t[:6] for _, body in sources for t in tokenize(body)}
        q_stems = {t[:6] for t in q_tokens}
        coverage = len(q_stems & src_stems) / len(q_stems) if q_stems else 0.0
        scored: list[tuple[float, int, str]] = []
        for sid, body in (sources if coverage >= 0.4 else []):
            for sent in _SENT_SPLIT.split(body.strip()):
                s_tokens = {t[:6] for t in tokenize(sent)}
                if not s_tokens:
                    continue
                overlap = len(q_stems & s_tokens)
                if overlap:
                    scored.append((overlap / (len(s_tokens) ** 0.5), int(sid), sent.strip()))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            text = ("I could not find this in the approved clinical sources. "
                    "Please consult the care team or a clinician.")
        else:
            picked, seen = [], set()
            for _, sid, sent in scored:
                if sent in seen:
                    continue
                seen.add(sent)
                picked.append(f"{sent} [{sid}]")
                if len(picked) == 4:
                    break
            text = " ".join(picked)
        latency = (time.perf_counter() - t0) * 1000
        return LLMResponse(text, self.model_id, len(prompt) // 4, len(text) // 4, latency)


@lru_cache
def get_llm(kind: str = "default") -> LLMClient:
    s = get_settings()
    if not s.is_aws:
        return LocalExtractiveLLM()
    model = {"default": s.llm_model_id, "fast": s.fast_llm_model_id, "judge": s.judge_model_id}[kind]
    return BedrockClaude(model, s.aws_region, s.guardrail_id, s.guardrail_version)
