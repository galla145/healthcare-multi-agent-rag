"""FastAPI service exposing the specialist agents and the orchestrated assistant."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from healthcare_agents import __version__
from healthcare_agents.agents.orchestrator import get_supervisor, specialists
from healthcare_agents.config import get_settings
from healthcare_agents.models import (
    AssistRequest,
    AssistResponse,
    Claim,
    ClaimValidationResult,
    ClinicalAnswer,
    ClinicalQuery,
    TriageRequest,
    TriageResult,
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


@asynccontextmanager
async def lifespan(_: FastAPI):
    specialists()  # warm up: build vector index, load anomaly model
    yield


app = FastAPI(
    title="Healthcare Multi-Agent RAG Platform",
    version=__version__,
    description="Triage, Clinical RAG and Claims Validation agents orchestrated by a Strands supervisor. "
                "All data in this demo is synthetic.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id", str(uuid.uuid4()))
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    response.headers["x-latency-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    response.headers["cache-control"] = "no-store"  # never cache clinical responses
    return response


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {"status": "ok", "version": __version__, "mode": s.mode, "orchestrator": get_supervisor().name}


@app.post("/v1/triage", response_model=TriageResult, dependencies=[Depends(require_api_key)])
def triage(req: TriageRequest) -> TriageResult:
    return specialists().triage.run(req)


@app.post("/v1/clinical/query", response_model=ClinicalAnswer, dependencies=[Depends(require_api_key)])
def clinical_query(req: ClinicalQuery) -> ClinicalAnswer:
    return specialists().clinical.run(req)


@app.post("/v1/claims/validate", response_model=ClaimValidationResult, dependencies=[Depends(require_api_key)])
def validate_claim(claim: Claim) -> ClaimValidationResult:
    return specialists().claims.run(claim)


@app.post("/v1/assist", response_model=AssistResponse, dependencies=[Depends(require_api_key)])
def assist(req: AssistRequest) -> AssistResponse:
    return get_supervisor().run(req)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    from healthcare_agents.api.ui import INDEX_HTML

    return INDEX_HTML
