"""Train, evaluate and package the claims anomaly detector.

    python -m healthcare_agents.anomaly.train            # train + metrics + model.tar.gz
    python -m healthcare_agents.anomaly.train --n 20000  # bigger synthetic set

Model: StandardScaler → IsolationForest trained on (mostly) normal claims.
Raw isolation scores are calibrated to [0,1] using the 1st/99th percentile of
training scores so the threshold is portable across retrains. The output
``model.tar.gz`` is directly deployable to a SageMaker SKLearn endpoint (see
``scripts/deploy_sagemaker.py``); the same script also works as a SageMaker
Training Job entry point (reads ``SM_MODEL_DIR``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from healthcare_agents.anomaly import inference
from healthcare_agents.anomaly.features import FEATURE_NAMES, featurize
from healthcare_agents.anomaly.synthetic import generate
from healthcare_agents.config import get_settings


def train(n: int = 6000, seed: int = 7, contamination: float = 0.05) -> tuple[dict, dict]:
    claims, labels, kinds = generate(n=n, seed=seed)
    x = np.vstack([featurize(c) for c in claims])
    y = np.asarray(labels)
    split = int(0.75 * n)
    x_tr, x_te, y_te = x[:split], x[split:], y[split:]
    kinds_te = kinds[split:]

    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)),
    ])
    pipe.fit(x_tr)
    raw_tr = -pipe.decision_function(x_tr)
    bundle = {
        "pipeline": pipe,
        "feature_names": FEATURE_NAMES,
        "calibration": {"p01": float(np.percentile(raw_tr, 1)), "p99": float(np.percentile(raw_tr, 99))},
        "version": time.strftime("%Y%m%d-%H%M%S"),
    }

    scores = inference.score(bundle, x_te)
    thr = get_settings().anomaly_threshold
    pred = (scores >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
    per_type = {
        k: float(np.mean(pred[[i for i, kk in enumerate(kinds_te) if kk == k]]))
        for k in sorted(set(kinds_te)) if k != "normal"
    }
    metrics = {
        "n_train": int(split), "n_test": int(n - split), "anomaly_rate_test": float(y_te.mean()),
        "roc_auc": round(float(roc_auc_score(y_te, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_te, scores)), 4),
        "threshold": thr, "precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4),
        "false_positive_rate": round(float(pred[y_te == 0].mean()), 4),
        "recall_by_anomaly_type": {k: round(v, 3) for k, v in per_type.items()},
        "model_version": bundle["version"],
    }
    return bundle, metrics


def package(bundle: dict, out_dir: Path) -> Path:
    """Write model.joblib and a SageMaker-ready model.tar.gz (model + code/inference.py)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "model.joblib")
    code_dir = out_dir / "code"
    code_dir.mkdir(exist_ok=True)
    shutil.copy(inference.__file__, code_dir / "inference.py")
    (code_dir / "requirements.txt").write_text("joblib\nnumpy\n")
    tar_path = out_dir / "model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(out_dir / "model.joblib", arcname="model.joblib")
        tar.add(code_dir, arcname="code")
    return tar_path


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path,
                    default=Path(os.environ.get("SM_MODEL_DIR", get_settings().artifacts_dir / "anomaly")))
    args = ap.parse_args()
    bundle, metrics = train(args.n, args.seed)
    tar = package(bundle, args.out)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Packaged SageMaker artifact: {tar}")


if __name__ == "__main__":  # pragma: no cover
    main()
