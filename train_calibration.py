"""Run Phase 2 calibration and threshold analysis on the Phase 1 training split."""

import argparse
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from utils import BASE_DIR, DATA_PATH as DEFAULT_DATA_PATH

METHODS = ("uncalibrated", "sigmoid", "isotonic")
HYPOTHETICAL_COSTS = {"1_to_1": 1, "5_to_1": 5, "10_to_1": 10}

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def threshold_results(y, scores):
    rows = []
    for cutoff in range(10, 91, 1):
        threshold = cutoff / 100
        predicted = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows.append({
            "threshold": threshold,
            "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted, zero_division=0),
            "f1": f1_score(y, predicted, zero_division=0),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "hypothetical_costs": {
                name: int(fp + cost * fn) for name, cost in HYPOTHETICAL_COSTS.items()
            },
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase1_dir", type=Path, help="Directory containing the trusted Phase 1 run")
    args = parser.parse_args()
    prior = json.loads((args.phase1_dir / "evaluation.json").read_text(encoding="utf-8"))
    winner = prior["selected_configuration"]
    if winner != "logistic_regression_with_contract":
        raise ValueError("Expected the Phase 1 Logistic Regression winner with contract.")
    # Clone the estimator configuration so no fitted Phase 1 state enters any fold.
    base = clone(joblib.load(args.phase1_dir / f"{winner}.joblib"))
    classifier = base["classifier"]
    if classifier.C != 100 or classifier.class_weight != "balanced":
        raise ValueError("Phase 1 artifact does not match the requested configuration.")
    source = DEFAULT_DATA_PATH.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != prior["dataset"]["sha256"]:
        raise ValueError("Dataset differs from Phase 1.")
    data = pd.read_csv(io.BytesIO(source))
    target = prior["dataset"]["target"]
    seed = prior["selection"]["random_state"]
    train_indices, _ = train_test_split(
        data.index, stratify=data[target], random_state=seed,
        test_size=prior["selection"]["test_size"],
    )
    columns = [field["name"] for field in prior["configurations"][winner]["feature_schema"]]
    X, y = data.loc[train_indices, columns], data.loc[train_indices, target]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y))
    estimators = {"uncalibrated": base}
    for method in METHODS[1:]:
        estimators[method] = CalibratedClassifierCV(
            base, method=method, ensemble=False,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        )

    oof = pd.DataFrame({"source_row_index": train_indices, "churned": y.to_numpy()})
    fold_ids = np.empty(len(y), dtype=int)
    for fold, (_, valid) in enumerate(folds, start=1):
        fold_ids[valid] = fold
    oof["outer_fold"] = fold_ids
    metrics, sweeps = {}, {}
    fig, (curve, histogram) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    curve.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for method, estimator in estimators.items():
        scores = cross_val_predict(estimator, X, y, cv=folds, method="predict_proba")[:, 1]
        oof[method] = scores
        observed, predicted = calibration_curve(y, scores, n_bins=10, strategy="uniform")
        bins = np.searchsorted(np.linspace(0, 1, 11)[1:-1], scores)
        counts = np.bincount(bins, minlength=10)
        metrics[method] = {
            "brier_score": brier_score_loss(y, scores),
            "log_loss": log_loss(y, scores),
            "outer_fold_metrics": [
                {"brier_score": brier_score_loss(y.iloc[valid], scores[valid]),
                 "log_loss": log_loss(y.iloc[valid], scores[valid])}
                for _, valid in folds
            ],
            "reliability_bins": [
                {"mean_probability": float(p), "observed_churn_rate": float(o), "count": int(n)}
                for p, o, n in zip(predicted, observed, counts[counts > 0], strict=True)
            ],
        }
        sweeps[method] = threshold_results(y, scores)
        curve.plot(predicted, observed, marker="o", label=method)
        histogram.stairs(counts, np.linspace(0, 1, 11), label=method)

    method = min(METHODS, key=lambda name: (metrics[name]["log_loss"], metrics[name]["brier_score"]))
    rows = sweeps[method]
    selected_thresholds = {
        "default": next(row for row in rows if row["threshold"] == 0.50),
        "max_f1": max(rows, key=lambda row: (row["f1"], row["threshold"])),
        "min_hypothetical_cost": {
            name: min(rows, key=lambda row: (row["hypothetical_costs"][name], -row["threshold"]))
            for name in HYPOTHETICAL_COSTS
        },
    }
    results = {
        "source_phase1": str(args.phase1_dir),
        "dataset_sha256": digest,
        "feature_schema": prior["configurations"][winner]["feature_schema"],
        "classifier_parameters": classifier.get_params(),
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("scikit-learn", "numpy", "pandas", "joblib", "scipy", "matplotlib")
        }},
        "methodology": {
            "training_rows": len(y), "churned": int(y.sum()), "random_state": seed,
            "cv": "Shared stratified shuffled outer five-fold CV. Sigmoid and isotonic use five inner folds with ensemble=False.",
            "calibration_selection": "Lowest pooled OOF log loss, then lowest Brier score.",
            "threshold_selection": "Inclusive >= threshold on 0.01 grid. Higher threshold breaks ties.",
            "limitation": "OOF results informed method and threshold choice and require independent validation. Historical test rows were not scored.",
        },
        "hypothetical_cost_definition": {"false_positive": 1, "false_negative": HYPOTHETICAL_COSTS},
        "calibration": metrics, "selected_method": method,
        "selected_thresholds": selected_thresholds, "threshold_sweeps": sweeps,
    }
    run_dir = BASE_DIR / "experiments" / f"phase2-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    curve.set(title="Training out-of-fold reliability (10 equal-width bins)",
              ylabel="Observed churn fraction", xlim=(0, 1), ylim=(0, 1))
    histogram.set(xlabel="Predicted churn probability", ylabel="Training customers per bin")
    curve.legend()
    histogram.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "reliability.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for metric in ("precision", "recall", "f1"):
        ax.plot([row["threshold"] for row in rows], [row[metric] for row in rows], label=metric)
    ax.axvline(0.50, linestyle="--", color="gray", label="Default threshold")
    ax.axvline(selected_thresholds["max_f1"]["threshold"], linestyle=":", color="black", label="Max F1")
    ax.set(title=f"Training out-of-fold threshold sweep ({method})",
           xlabel="Decision threshold", ylabel="Score", ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "thresholds.png", dpi=160)
    plt.close(fig)
    for name, estimator in estimators.items():
        joblib.dump(estimator.fit(X, y), run_dir / f"{name}.joblib")
    (run_dir / "oof_predictions.json").write_text(oof.to_json(orient="records", double_precision=15), encoding="utf-8")
    (run_dir / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(run_dir)


if __name__ == "__main__":
    main()
