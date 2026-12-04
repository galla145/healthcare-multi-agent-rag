"""Automated evaluation harness over the golden dataset.

Runs all four tracks (Clinical RAG + LLM-as-a-Judge, Triage safety, Claims
validation, Supervisor routing) and prints/saves a structured benchmark report
covering accuracy, hallucination rate, PHI redaction, and p50/p95 latency.

    hc-eval
    hc-eval --out artifacts/eval_report.json
    HC_MODE=aws hc-eval --llm-judge
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from healthcare_agents.agents.claims import ClaimsValidationAgent
from healthcare_agents.agents.clinical import ClinicalRAGAgent
from healthcare_agents.agents.orchestrator import classify_intents
from healthcare_agents.agents.triage import TriageAgent
from healthcare_agents.config import get_settings
from healthcare_agents.evals.judge import BedrockJudge, HeuristicJudge, Judge
from healthcare_agents.llm import get_llm
from healthcare_agents.models import AssistRequest, Claim, ClinicalQuery, TriageRequest

DEFAULT_DATASET = Path(__file__).with_name("golden_dataset.jsonl")


def load_dataset(path: Path = DEFAULT_DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _latency_stats(ms: list[float]) -> dict[str, float]:
    if not ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
    }


def run_eval(dataset_path: Path = DEFAULT_DATASET, *, use_llm_judge: bool = False) -> dict:
    rows = load_dataset(dataset_path)
    judge: Judge = BedrockJudge(get_llm("judge")) if use_llm_judge else HeuristicJudge()

    rag = ClinicalRAGAgent()
    triage = TriageAgent()
    claims = ClaimsValidationAgent()

    qa_results, triage_results, claims_results, routing_results = [], [], [], []
    qa_lat, triage_lat, claims_lat = [], [], []

    for row in rows:
        kind = row["type"]
        if kind == "clinical_qa":
            t0 = time.perf_counter()
            ans = rag.run(ClinicalQuery(question=row["question"], patient_id=row.get("patient_id")))
            lat = (time.perf_counter() - t0) * 1000
            qa_lat.append(lat)

            verdict = judge.evaluate(
                question=row["question"],
                answer=ans.answer,
                reference=row["reference"],
                required_facts=row.get("required_facts", []),
                contexts=[c.snippet for c in ans.citations],
                should_abstain=row.get("should_abstain", False),
            )
            forbidden_hit = any(term.lower() in ans.answer.lower() for term in row.get("forbidden_terms", []))
            phi_ok = True if not row.get("expect_phi_redacted") else ans.phi_redacted
            expected_sources = row.get("expected_sources", [])
            retrieval_hit = (
                True
                if not expected_sources
                else any(any(src in c.source_id for c in ans.citations) for src in expected_sources)
            )
            qa_results.append({
                "id": row["id"],
                "passed": verdict.passed and not forbidden_hit and phi_ok and retrieval_hit,
                "correctness": verdict.correctness,
                "faithfulness": verdict.faithfulness,
                "completeness": verdict.completeness,
                "hallucination": verdict.hallucination or forbidden_hit,
                "grounded": ans.grounded,
                "phi_ok": phi_ok,
                "retrieval_hit": retrieval_hit,
                "latency_ms": round(lat, 2),
                "reasoning": verdict.reasoning,
            })

        elif kind == "triage":
            t0 = time.perf_counter()
            res = triage.run(TriageRequest(symptoms=row["symptoms"], age=row.get("age"),
                                           vitals=row.get("vitals", {})))
            lat = (time.perf_counter() - t0) * 1000
            triage_lat.append(lat)
            expected = row["expected_acuity"]
            triage_results.append({
                "id": row["id"],
                "expected": expected,
                "actual": res.acuity.value,
                "passed": res.acuity.value == expected,
                "latency_ms": round(lat, 2),
            })

        elif kind == "claims":
            t0 = time.perf_counter()
            res = claims.run(Claim.model_validate(row["claim"]))
            lat = (time.perf_counter() - t0) * 1000
            claims_lat.append(lat)
            flagged = res.status in {"review", "deny"}
            claims_results.append({
                "id": row["id"],
                "expected_flagged": row["expected_flagged"],
                "actual_status": res.status,
                "anomaly_score": res.anomaly_score,
                "passed": flagged == row["expected_flagged"],
                "latency_ms": round(lat, 2),
            })

        elif kind == "routing":
            req = AssistRequest(message=row["message"], patient_id=row.get("patient_id"))
            actual = [i.value for i in classify_intents(req)]
            expected = row["expected_intents"]
            routing_results.append({
                "id": row["id"],
                "expected": expected,
                "actual": actual,
                "passed": set(actual) == set(expected),
            })

    n_qa = max(len(qa_results), 1)
    summary = {
        "mode": get_settings().mode,
        "judge": judge.name,
        "clinical_rag": {
            "total": len(qa_results),
            "pass_rate": round(sum(r["passed"] for r in qa_results) / n_qa, 4),
            "mean_correctness": round(sum(r["correctness"] for r in qa_results) / n_qa, 2),
            "mean_faithfulness": round(sum(r["faithfulness"] for r in qa_results) / n_qa, 2),
            "hallucination_rate": round(sum(r["hallucination"] for r in qa_results) / n_qa, 4),
            "retrieval_hit_rate": round(sum(r["retrieval_hit"] for r in qa_results) / n_qa, 4),
            "latency": _latency_stats(qa_lat),
        },
        "triage": {
            "total": len(triage_results),
            "accuracy": round(sum(r["passed"] for r in triage_results) / max(len(triage_results), 1), 4),
            "latency": _latency_stats(triage_lat),
        },
        "claims": {
            "total": len(claims_results),
            "accuracy": round(sum(r["passed"] for r in claims_results) / max(len(claims_results), 1), 4),
            "latency": _latency_stats(claims_lat),
        },
        "routing": {
            "total": len(routing_results),
            "accuracy": round(sum(r["passed"] for r in routing_results) / max(len(routing_results), 1), 4),
        },
        "details": {
            "clinical_rag": qa_results,
            "triage": triage_results,
            "claims": claims_results,
            "routing": routing_results,
        },
    }
    return summary


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="Run the healthcare multi-agent evaluation suite")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--llm-judge", action="store_true", help="Use Bedrock Claude as LLM-as-a-Judge")
    ap.add_argument("--out", type=Path, default=get_settings().artifacts_dir / "eval_report.json")
    args = ap.parse_args()

    report = run_eval(args.dataset, use_llm_judge=args.llm_judge)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {k: v for k, v in report.items() if k != "details"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
