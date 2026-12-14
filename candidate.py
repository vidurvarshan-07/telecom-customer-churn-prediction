"""Load and explain the versioned Phase 3 deployment candidate."""

import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

CANDIDATE_DIR = Path(__file__).resolve().parent / "model" / "candidates" / "v1"
NUMERIC = ("tenure_months", "monthly_charges", "support_calls")
FEATURES = (*NUMERIC, "contract")


def load_candidate(directory=CANDIDATE_DIR):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if tuple(metadata["features"]) != FEATURES:
        raise ValueError("Candidate metadata has an incompatible feature schema.")
    if metadata["sklearn_version"] != sklearn.__version__:
        raise ValueError("Candidate requires scikit-learn " + metadata["sklearn_version"])
    artifact = directory / "sigmoid.joblib"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != metadata["artifact_sha256"]:
        raise ValueError("Candidate artifact checksum mismatch.")
    model = joblib.load(artifact)
    if tuple(model.feature_names_in_) != FEATURES or set(model.classes_) != {0, 1}:
        raise ValueError("Candidate model has incompatible features or classes.")
    if model.method != "sigmoid" or model.ensemble is not False or len(model.calibrated_classifiers_) != 1:
        raise ValueError("Expected a single sigmoid-calibrated estimator.")
    base = model.calibrated_classifiers_[0].estimator
    categories = base["preprocess"].named_transformers_["contract"].categories_[0]
    if list(categories) != metadata["contract_categories"]:
        raise ValueError("Candidate contract categories do not match the encoder.")
    if not 0 < metadata["threshold"] < 1:
        raise ValueError("Invalid candidate decision threshold.")
    return model, metadata


def customer_frame(values, metadata):
    if set(values) != set(FEATURES):
        raise ValueError("Enter all four expected customer features.")
    row, warnings = {}, []
    for name in NUMERIC:
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        if value < 0 or (name == "monthly_charges" and value == 0):
            raise ValueError(f"{name} is outside its valid domain.")
        if name != "monthly_charges" and value != int(value):
            raise ValueError(f"{name} must be a whole number.")
        ref = metadata["training_reference"][name]
        if not ref["min"] <= value <= ref["max"]:
            warnings.append(f"{name} is outside the training range ({ref['min']:g}–{ref['max']:g}).")
        row[name] = float(value) if name == "monthly_charges" else int(value)
    if values["contract"] not in metadata["contract_categories"]:
        raise ValueError("Select a supported contract type.")
    row["contract"] = values["contract"]
    return pd.DataFrame([row], columns=FEATURES), warnings


def predict_candidate(model, metadata, row):
    positive = list(model.classes_).index(1)
    probability = float(model.predict_proba(row)[0, positive])
    return probability, probability >= metadata["threshold"]


def log_odds_contributions(model, row):
    base = model.calibrated_classifiers_[0].estimator
    preprocessing = base["preprocess"]
    classifier = base["classifier"]
    transformed = preprocessing.transform(row)
    contributions = np.asarray(transformed[0]) * classifier.coef_[0]
    numeric = contributions[preprocessing.output_indices_["numeric"]]
    contract = contributions[preprocessing.output_indices_["contract"]].sum()
    return float(classifier.intercept_[0]), dict(zip(FEATURES, [*numeric, contract], strict=True))
