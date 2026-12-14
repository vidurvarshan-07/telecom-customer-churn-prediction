"""Package the completed Phase 2 sigmoid model and its evidence for the app."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from candidate import CANDIDATE_DIR, FEATURES, NUMERIC
from utils import DATA_PATH as DEFAULT_DATA_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase1", type=Path)
    parser.add_argument("phase2", type=Path)
    parser.add_argument("--output", type=Path, default=CANDIDATE_DIR,
                        help="New bundle directory. An existing directory is never overwritten.")
    args = parser.parse_args()
    phase1, phase2 = args.phase1, args.phase2
    first = json.loads((phase1 / "evaluation.json").read_text(encoding="utf-8"))
    second = json.loads((phase2 / "evaluation.json").read_text(encoding="utf-8"))
    source = DEFAULT_DATA_PATH.read_bytes()
    if not hashlib.sha256(source).hexdigest() == first["dataset"]["sha256"] == second["dataset_sha256"]:
        raise ValueError("Experiment and dataset hashes disagree.")
    data = pd.read_csv(io.BytesIO(source))
    split = first["selection"]
    training, _ = train_test_split(
        data, stratify=data["churned"], random_state=split["random_state"], test_size=split["test_size"],
    )
    artifact = (phase2 / "sigmoid.joblib").read_bytes()
    model = joblib.load(io.BytesIO(artifact))
    base = model.calibrated_classifiers_[0].estimator
    metadata = {
        "version": "v1",
        "model_name": "Sigmoid-calibrated Logistic Regression",
        "features": list(FEATURES),
        "contract_categories": base["preprocess"].named_transformers_["contract"].categories_[0].tolist(),
        "threshold": second["selected_thresholds"]["max_f1"]["threshold"],
        "training_reference": {
            name: {stat: float(getattr(training[name], stat)()) for stat in ("min", "max", "mean")}
            for name in NUMERIC
        },
        "artifact_sha256": hashlib.sha256(artifact).hexdigest(),
        "dataset_sha256": second["dataset_sha256"],
        "sklearn_version": second["versions"]["scikit-learn"],
        "source_runs": [phase1.name, phase2.name],
        "dependency_versions": second["versions"],
        "classifier_parameters": second["classifier_parameters"],
        "phase1_training_cv": first["configurations"][first["selected_configuration"]]["cv"],
        "phase1_uncalibrated_historical_test": first["selected_test_metrics"],
        "phase2_training_oof": {
            "calibration": {name: {key: scores[key] for key in ("brier_score", "log_loss")}
                            for name, scores in second["calibration"].items()},
            "threshold_results": second["selected_thresholds"]["max_f1"],
            "training_rows": second["methodology"]["training_rows"],
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "sigmoid.joblib").write_bytes(artifact)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
