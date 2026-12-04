"""Central configuration.

Every AWS integration has a *local* twin so the whole platform runs offline
(`HC_MODE=local`, the default) for development, CI and reviewers without an AWS
account. Set `HC_MODE=aws` to route calls to Amazon Bedrock, Bedrock Knowledge
Bases and SageMaker.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HC_", env_file=".env", extra="ignore")

    mode: Literal["local", "aws"] = "local"
    aws_region: str = "us-east-1"
    # "auto" → Strands supervisor in AWS mode, deterministic router locally
    orchestrator: Literal["auto", "strands", "local"] = "auto"

    # --- Amazon Bedrock -------------------------------------------------------------
    llm_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    fast_llm_model_id: str = "anthropic.claude-3-5-haiku-20241022-v1:0"
    judge_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    embedding_dimensions: int = 1024
    guardrail_id: str | None = None
    guardrail_version: str = "DRAFT"

    # --- Bedrock Knowledge Bases ------------------------------------------------------
    clinical_kb_id: str | None = None
    ehr_kb_id: str | None = None
    retrieval_top_k: int = 5
    min_relevance_score: float = 0.25

    # --- SageMaker --------------------------------------------------------------------
    anomaly_endpoint_name: str = "claims-anomaly-detector"
    anomaly_threshold: float = 0.6

    # --- Local paths ------------------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")

    # --- Security / compliance --------------------------------------------------------
    redact_phi: bool = True
    audit_log_path: Path = Field(default=PROJECT_ROOT / "artifacts" / "audit.log.jsonl")
    api_key: str | None = None  # if set, FastAPI requires the X-API-Key header

    @property
    def is_aws(self) -> bool:
        return self.mode == "aws"


@lru_cache
def get_settings() -> Settings:
    return Settings()
