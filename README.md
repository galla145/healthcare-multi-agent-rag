# AWS Multi-Agent Healthcare & Clinical RAG Platform

[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest%20(22%20passed)-brightgreen)](#testing--evaluation-benchmarks)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![AWS](https://img.shields.io/badge/AWS-Bedrock%20AgentCore%20%7C%20Strands%20%7C%20SageMaker-orange)](#aws-deployment)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](#license)

A production-structured multi-agent healthcare assistant built on **Amazon Bedrock AgentCore**, **Strands Agents**, **Amazon Bedrock Knowledge Bases** (**Titan Text Embeddings V2** + **Claude**), **Amazon SageMaker**, and **FastAPI** — complete with HIPAA-aligned PHI safeguards, an automated **LLM-as-a-Judge** evaluation harness, and a zero-dependency local mode (`HC_MODE=local`) so reviewers can run every endpoint, test, and benchmark offline in seconds.

> **Disclaimer:** All clinical guidelines, EHR records (`SYN-1001`–`SYN-1003`), and claims datasets in this repository are synthetic and for software engineering demonstration only.

---

## Architecture

```mermaid
flowchart LR
    User["Clinician / Patient / Reviewer<br/>(FastAPI UI & REST / AgentCore Runtime)"] --> PHI["PHI Redaction &<br/>SHA-256 Audit Log"]
    PHI --> Sup["Strands Agents Supervisor<br/>(Bedrock Claude / Local Router Fallback)"]

    Sup -->|agent-as-tool| Triage["Triage Agent<br/>Deterministic Red-Flag Floor + Vitals + LLM"]
    Sup -->|agent-as-tool| RAG["Clinical RAG Agent<br/>Relevance Gate + Citation Validator"]
    Sup -->|agent-as-tool| Claims["Claims Validation Agent<br/>NCCI/MUE Rules + ML Anomaly Score"]

    RAG --> KB["Bedrock Knowledge Bases<br/>(Titan Embeddings V2 + patient_id filter)"]
    RAG --> Claude["Amazon Bedrock Claude<br/>(Converse API + Guardrails)"]
    Claims --> SM["Amazon SageMaker Endpoint<br/>(SKLearn IsolationForest model.tar.gz)"]

    RAG -.-> Judge["LLM-as-a-Judge Suite<br/>(Golden Dataset: Correctness, Faithfulness, Latency)"]
```

### Key Engineering Highlights

1. **Multi-Agent Orchestration (`StrandsSupervisor` + `BedrockAgentCoreApp`)**
   - Uses the Strands Agents **"agents as tools"** pattern (`triage_patient`, `search_clinical_knowledge`, `validate_claim`) inside [`src/healthcare_agents/agents/orchestrator.py`](src/healthcare_agents/agents/orchestrator.py), deployed via [`src/healthcare_agents/agentcore_app.py`](src/healthcare_agents/agentcore_app.py) (`BedrockAgentCoreApp`).
   - Wrapped in `ResilientSupervisor` so Bedrock outages automatically degrade gracefully to the deterministic `LocalSupervisor`.

2. **HIPAA-Aligned Clinical RAG Pipeline**
   - **Pre-egress PHI redaction** ([`src/healthcare_agents/security/phi.py`](src/healthcare_agents/security/phi.py)): strips names, SSNs, MRNs, phone numbers, emails, DOBs, street addresses, and ZIP+4 before embedding, logging, or LLM calls, layered with Amazon Bedrock Guardrails (`scripts/setup_bedrock_guardrail.py`).
   - **Patient-scoped retrieval** ([`src/healthcare_agents/rag/retriever.py`](src/healthcare_agents/rag/retriever.py)): EHR summaries are strictly filtered by `patient_id` metadata so one patient's chart can never leak into another patient's context.
   - **Groundedness & citation verification** ([`src/healthcare_agents/rag/pipeline.py`](src/healthcare_agents/rag/pipeline.py)): abstains when retrieval falls below `min_relevance_score`, strips hallucinated `[n]` citation markers, and writes SHA-256-hashed audit entries ([`src/healthcare_agents/security/audit.py`](src/healthcare_agents/security/audit.py)).

3. **Real-Time Claims Anomaly Detection (Rules + Amazon SageMaker)**
   - Extracts 15 de-identified numeric claim features ([`src/healthcare_agents/anomaly/features.py`](src/healthcare_agents/anomaly/features.py)) so PHI never crosses the SageMaker boundary.
   - Trains a calibrated `StandardScaler` + `IsolationForest` pipeline ([`src/healthcare_agents/anomaly/train.py`](src/healthcare_agents/anomaly/train.py)), packages `model.tar.gz` with a SageMaker SKLearn `inference.py` handler ([`src/healthcare_agents/anomaly/inference.py`](src/healthcare_agents/anomaly/inference.py)), and layers explainable NCCI unbundling, MUE unit limits, upcoding, and demographic edits ([`src/healthcare_agents/anomaly/rules.py`](src/healthcare_agents/anomaly/rules.py)).

4. **Automated LLM-as-a-Judge & Safety Evaluation Suite**
   - Evaluates 45 golden test cases across 4 tracks (`clinical_qa`, `triage`, `claims`, `routing`) in [`src/healthcare_agents/evals/golden_dataset.jsonl`](src/healthcare_agents/evals/golden_dataset.jsonl) using either `BedrockJudge` (Claude) or deterministic `HeuristicJudge` ([`src/healthcare_agents/evals/judge.py`](src/healthcare_agents/evals/judge.py)).

---

## Quickstart (Local Mode — Zero AWS Account Required)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,aws]"

# 1. Train & package the SageMaker anomaly model (creates artifacts/anomaly/model.tar.gz)
hc-train-anomaly --n 6000

# 2. Run the automated evaluation suite
hc-eval --out artifacts/eval_report.json

# 3. Start the FastAPI server + interactive web console
uvicorn healthcare_agents.api.main:app --reload
# Open http://localhost:8000 (API docs at http://localhost:8000/docs)
```

### Example API Calls

```bash
# Multi-agent orchestrated request (triage + trace)
curl -s -X POST http://localhost:8000/v1/assist \
  -H "Content-Type: application/json" \
  -d '{"message": "I have crushing chest pain radiating to my left arm and I am sweating.", "age": 58}'

# Patient-scoped Clinical RAG query
curl -s -X POST http://localhost:8000/v1/clinical/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were this patients discharge medications?", "patient_id": "SYN-1001"}'

# Real-time Claims Validation (rules + anomaly score)
curl -s -X POST http://localhost:8000/v1/claims/validate \
  -H "Content-Type: application/json" \
  -d '{"claim_id":"CLM-100","patient_id":"SYN-2004","provider_npi":"1234567890","date_of_service":"2026-04-04","place_of_service":"11","patient_age":58,"patient_sex":"F","lines":[{"cpt_code":"99213","icd10_codes":["E11.9"],"units":1,"charge_amount":150},{"cpt_code":"80053","icd10_codes":["E11.9"],"units":1,"charge_amount":20},{"cpt_code":"80048","icd10_codes":["E11.9"],"units":1,"charge_amount":16}]}'
```

---

## Testing & Evaluation Benchmarks

Verified with `ruff check src tests`, `pytest --cov=healthcare_agents`, `hc-train-anomaly --n 6000`, and `hc-eval` (`HC_MODE=local`):

| Suite / Benchmark | Metric | Measured Result |
|---|---|---|
| **Pytest Suite (`22 tests`)** | Pass Rate / Coverage | **22/22 passed (100%)**, **88% coverage** |
| **Clinical RAG Eval (`18 cases`)** | Pass Rate / Faithfulness | **94.44% pass**, **5.0 / 5.0 faithfulness**, **4.78 / 5.0 correctness** |
| **Clinical RAG Hallucination & Hit** | Hallucination / Retrieval Hit | **0.0% hallucination rate**, **100% retrieval hit rate** (`p95: 1.88 ms`) |
| **Triage Safety Eval (`13 cases`)** | Acuity Accuracy | **100.0%** (`p95: 1.69 ms`) |
| **Claims Validation (`8 cases`)** | Flag Accuracy | **100.0%** |
| **Supervisor Routing (`6 cases`)** | Intent Routing Accuracy | **100.0%** |
| **SageMaker Anomaly Model (`n=6000`)** | ROC-AUC / Recall | **0.8999 ROC-AUC**, **0.7262 recall**, **5.86% FPR** |

---

## AWS Deployment

```bash
# 1. Export KB chunks + .metadata.json sidecars and upload to KMS-encrypted S3
hc-ingest --upload-bucket my-hipaa-kb-bucket --prefix kb/

# 2. Provision Bedrock Guardrail for PII/PHI anonymization
python scripts/setup_bedrock_guardrail.py --region us-east-1

# 3. Deploy the trained IsolationForest artifact to an Amazon SageMaker endpoint
python scripts/deploy_sagemaker.py \
  --bucket my-ml-artifacts-bucket \
  --role-arn arn:aws:iam::123456789012:role/SageMakerExecRole \
  --endpoint-name claims-anomaly-detector

# 4. Launch the Strands supervisor on Amazon Bedrock AgentCore Runtime
agentcore configure --entrypoint src/healthcare_agents/agentcore_app.py --name healthcare_supervisor
agentcore launch
```

Or run the FastAPI service as a container:

```bash
docker build -t healthcare-multi-agent-rag .
docker run -p 8000:8000 healthcare-multi-agent-rag
```

---

## Project Structure

```text
healthcare-multi-agent-rag/
├── data/
│   ├── guidelines/              # Synthetic clinical guidelines & coding compliance docs
│   └── ehr/                     # Synthetic de-identified patient EHR JSON records
├── scripts/
│   ├── deploy_sagemaker.py      # Uploads model.tar.gz & deploys SageMaker SKLearn endpoint
│   └── setup_bedrock_guardrail.py
├── src/healthcare_agents/
│   ├── agents/                  # Triage, Clinical RAG, Claims, Strands Supervisor
│   ├── anomaly/                 # Feature engineering, NCCI/MUE rules, IsolationForest & inference.py
│   ├── api/                     # FastAPI endpoints & single-page console
│   ├── evals/                   # Golden dataset, Bedrock LLM-as-a-Judge & runner
│   ├── rag/                     # Titan embeddings, KB ingestion, hybrid retriever, pipeline
│   ├── security/                # PHI redaction & SHA-256 audit logger
│   └── agentcore_app.py         # Bedrock AgentCore Runtime entrypoint
├── tests/                       # 22 unit & integration tests
├── Dockerfile
└── pyproject.toml
```

## License

MIT
