"""Tests for claims feature engineering, coding rules, SageMaker handler & ML model."""

from __future__ import annotations

from datetime import date

from healthcare_agents.agents.claims import ClaimsValidationAgent
from healthcare_agents.anomaly import inference
from healthcare_agents.anomaly.features import FEATURE_NAMES, featurize
from healthcare_agents.anomaly.scorer import LocalAnomalyScorer
from healthcare_agents.anomaly.train import package, train
from healthcare_agents.models import Claim, ClaimLine


def _claim(*lines: ClaimLine, sex: str = "F", age: int = 45, cid: str = "CLM-T1") -> Claim:
    return Claim(
        claim_id=cid,
        patient_id="SYN-9001",
        provider_npi="1234567890",
        date_of_service=date(2026, 4, 1),
        place_of_service="11",
        patient_age=age,
        patient_sex=sex,
        lines=list(lines),
    )


def test_featurizer_shape_and_sagemaker_handler(tmp_path):
    bundle, metrics = train(n=1200, seed=7)
    assert metrics["roc_auc"] > 0.85
    tar_path = package(bundle, tmp_path)
    assert tar_path.exists()

    loaded = inference.model_fn(str(tmp_path))
    x = featurize(_claim(ClaimLine(cpt_code="99213", icd10_codes=["J06.9"], units=1, charge_amount=140.0)))
    assert x.shape == (len(FEATURE_NAMES),)
    parsed = inference.input_fn(f'{{"instances": [{x.tolist()}]}}', "application/json")
    pred = inference.predict_fn(parsed, loaded)
    assert 0.0 <= pred["scores"][0] <= 1.0


def test_claims_agent_approves_clean_and_flags_anomalous(tmp_path):
    bundle, _ = train(n=1500, seed=7)
    package(bundle, tmp_path)
    agent = ClaimsValidationAgent(scorer=LocalAnomalyScorer(tmp_path / "model.joblib"))

    clean = _claim(ClaimLine(cpt_code="99213", icd10_codes=["J06.9"], units=1, charge_amount=140.0))
    res_clean = agent.run(clean)
    assert res_clean.status == "approve"
    assert not res_clean.rule_findings

    unbundled_sex_mismatch = _claim(
        ClaimLine(cpt_code="80053", icd10_codes=["E11.9"], units=1, charge_amount=22.0),
        ClaimLine(cpt_code="80048", icd10_codes=["E11.9"], units=1, charge_amount=18.0),
        ClaimLine(cpt_code="G0101", icd10_codes=["Z00.00"], units=1, charge_amount=60.0),
        sex="M",
    )
    res_bad = agent.run(unbundled_sex_mismatch)
    assert res_bad.status == "deny"
    rules = {f.rule for f in res_bad.rule_findings}
    assert {"UNBUNDLING", "SEX_MISMATCH"} <= rules
