"""Reusable data loading, validation, model loading, and prediction helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = (
    BASE_DIR / "data" / "customers.csv"
    if (BASE_DIR / "data" / "customers.csv").exists()
    else BASE_DIR / "customers.csv"
)
MODEL_DIR = BASE_DIR / "model"
METRICS_PATH = MODEL_DIR / "metrics.json"

FEATURE_COLUMNS = ["tenure_months", "monthly_charges", "support_calls"]
REQUIRED_CSV_COLUMNS = FEATURE_COLUMNS + ["churned"]

MODEL_REGISTRY = {
    "logistic_regression": {
        "label": "Logistic Regression (Default — Best F1 & Recall)",
        "short_name": "Logistic Regression",
        "path": MODEL_DIR / "logistic_regression_model.pkl",
        "supports_calibrated_proba": True,
        "description": (
            "Selected as the default model because it achieved the highest test "
            "F1-score (69.50%) and recall (65.33%), catching more churning customers "
            "and providing calibrated churn probabilities."
        ),
    },
    "baseline_knn": {
        "label": "Baseline KNN (K=5, Stratified)",
        "short_name": "Baseline KNN (K=5)",
        "path": MODEL_DIR / "knn_baseline_model.pkl",
        "supports_calibrated_proba": False,
        "description": (
            "StandardScaler + K-Nearest Neighbors with K=5, uniform weights, and "
            "Euclidean distance on the stratified split (F1-score: 68.15%, Recall: 61.33%)."
        ),
    },
    "tuned_knn": {
        "label": "Tuned KNN (K=19, Distance, Manhattan)",
        "short_name": "Tuned KNN (K=19)",
        "path": MODEL_DIR / "churn_model.pkl",
        "supports_calibrated_proba": False,
        "description": (
            "GridSearchCV-tuned KNN (K=19, distance weighting, Manhattan distance) "
            "selected by 5-fold CV F1-score (71.65% CV F1; 64.12% test F1, 56.00% test recall)."
        ),
    },
}


def load_customers_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the customer churn dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Customer dataset was not found at expected location: {csv_path.name}"
        )

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Dataset file is empty.")

    df = df.copy()
    df["churn_label"] = df["churned"].map({0: "Stayed", 1: "Churned"})
    return df


def compute_dataset_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute summary KPIs directly from the actual dataset."""
    total = int(len(df))
    churned = int((df["churned"] == 1).sum())
    stayed = int((df["churned"] == 0).sum())
    churn_rate = (churned / total * 100.0) if total > 0 else 0.0
    return {
        "total_customers": total,
        "churned_customers": churned,
        "retained_customers": stayed,
        "churn_rate_pct": churn_rate,
    }


def load_evaluation_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load saved evaluation metrics JSON produced by train.py."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            "Evaluation metrics file (model/metrics.json) not found. "
            "Run `python train.py` to generate models and metrics."
        )
    with metrics_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_saved_pipeline(model_key: str) -> Any:
    """Load a saved Scikit-learn Pipeline by registry key."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model key: {model_key}")
    model_path = MODEL_REGISTRY[model_key]["path"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model file not found ({model_path.name}). "
            "Run `python train.py` first."
        )
    return joblib.load(model_path)


def validate_customer_input(
    tenure_months: Any,
    monthly_charges: Any,
    support_calls: Any,
) -> tuple[bool, list[str], list[str], pd.DataFrame | None]:
    """Validate user inputs before sending them to the ML pipeline."""
    errors: list[str] = []
    warnings: list[str] = []

    def _parse_number(val: Any, name: str) -> float | None:
        if val is None or isinstance(val, bool):
            errors.append(f"{name} is required.")
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"{name} must be a valid number.")
            return None
        if math.isnan(num) or math.isinf(num):
            errors.append(f"{name} must be a finite number.")
            return None
        return num

    tenure = _parse_number(tenure_months, "Tenure Months")
    charges = _parse_number(monthly_charges, "Monthly Charges")
    calls = _parse_number(support_calls, "Support Calls")

    if tenure is not None:
        if tenure < 0 or tenure > 120:
            errors.append("Tenure Months must be between 0 and 120 months.")
        elif not tenure.is_integer():
            errors.append("Tenure Months must be a whole number.")
        elif tenure == 0 or tenure > 71:
            warnings.append(
                "Note: Training data covers 1 to 71 tenure months; "
                "values outside that range are extrapolated."
            )

    if charges is not None:
        if charges <= 0 or charges > 10000:
            errors.append("Monthly Charges must be greater than 0 and at most 10,000.")
        elif charges < 301 or charges > 1499:
            warnings.append(
                "Note: Training data covers monthly charges from 301 to 1,499; "
                "values outside that range are extrapolated."
            )

    if calls is not None:
        if calls < 0 or calls > 50:
            errors.append("Support Calls must be between 0 and 50.")
        elif not calls.is_integer():
            errors.append("Support Calls must be a whole number.")
        elif calls > 7:
            warnings.append(
                "Note: Training data covers 0 to 7 support calls; "
                "higher counts are extrapolated."
            )

    if errors:
        return False, errors, warnings, None

    input_df = pd.DataFrame(
        [
            {
                "tenure_months": int(tenure),
                "monthly_charges": float(charges),
                "support_calls": int(calls),
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    return True, [], warnings, input_df


def run_prediction(pipeline: Any, model_key: str, input_df: pd.DataFrame) -> dict[str, Any]:
    """Run inference with a loaded Pipeline and return prediction details."""
    pred_class = int(pipeline.predict(input_df)[0])
    label = "Likely to Churn" if pred_class == 1 else "Likely to Stay"

    supports_proba = MODEL_REGISTRY[model_key]["supports_calibrated_proba"]
    churn_prob: float | None = None
    stay_prob: float | None = None

    if supports_proba and hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        stay_prob = float(probs[0])
        churn_prob = float(probs[1])

    return {
        "prediction": pred_class,
        "label": label,
        "supports_calibrated_proba": supports_proba,
        "churn_probability": churn_prob,
        "stay_probability": stay_prob,
    }


def explain_prediction_plain_english(
    input_df: pd.DataFrame,
    df: pd.DataFrame,
    prediction: int,
) -> list[str]:
    """Build beginner-friendly feature comparisons against dataset averages."""
    row = input_df.iloc[0]
    stayed_means = df[df["churned"] == 0][FEATURE_COLUMNS].mean()
    churned_means = df[df["churned"] == 1][FEATURE_COLUMNS].mean()

    reasons: list[str] = []

    tenure = row["tenure_months"]
    if tenure <= churned_means["tenure_months"]:
        reasons.append(
            f"**Short Tenure ({int(tenure)} months):** Customers who churned averaged "
            f"{churned_means['tenure_months']:.1f} months, whereas retained customers "
            f"averaged {stayed_means['tenure_months']:.1f} months. Newer customers typically "
            "have higher churn risk."
        )
    elif tenure >= stayed_means["tenure_months"]:
        reasons.append(
            f"**Long Tenure ({int(tenure)} months):** This matches or exceeds the retained "
            f"customer average ({stayed_means['tenure_months']:.1f} months), which is "
            "strongly associated with staying."
        )
    else:
        reasons.append(
            f"**Moderate Tenure ({int(tenure)} months):** Falls between the churned average "
            f"({churned_means['tenure_months']:.1f} months) and retained average "
            f"({stayed_means['tenure_months']:.1f} months)."
        )

    charges = row["monthly_charges"]
    if charges >= churned_means["monthly_charges"]:
        reasons.append(
            f"**Higher Monthly Charges ({charges:,.0f}):** Above the churned customer average "
            f"({churned_means['monthly_charges']:,.0f}) and retained average "
            f"({stayed_means['monthly_charges']:,.0f}); higher bills increase churn pressure."
        )
    elif charges <= stayed_means["monthly_charges"]:
        reasons.append(
            f"**Lower Monthly Charges ({charges:,.0f}):** Below the retained customer average "
            f"({stayed_means['monthly_charges']:,.0f}), which helps reduce churn risk."
        )
    else:
        reasons.append(
            f"**Moderate Monthly Charges ({charges:,.0f}):** Between the retained average "
            f"({stayed_means['monthly_charges']:,.0f}) and churned average "
            f"({churned_means['monthly_charges']:,.0f})."
        )

    calls = row["support_calls"]
    if calls >= 3:
        reasons.append(
            f"**Frequent Support Calls ({int(calls)}):** Churned customers averaged "
            f"{churned_means['support_calls']:.1f} calls compared to "
            f"{stayed_means['support_calls']:.1f} for retained customers. Repeated support "
            "contacts are the strongest churn signal in this dataset."
        )
    elif calls <= 1:
        reasons.append(
            f"**Low Support Calls ({int(calls)}):** At or below the retained customer average "
            f"({stayed_means['support_calls']:.1f} calls), indicating fewer service issues."
        )
    else:
        reasons.append(
            f"**Moderate Support Calls ({int(calls)}):** Near the middle of the retained "
            f"({stayed_means['support_calls']:.1f}) and churned ({churned_means['support_calls']:.1f}) averages."
        )

    if prediction == 1:
        reasons.append(
            "**Recommended Action:** Consider proactive retention outreach (such as a billing "
            "review, loyalty discount, or dedicated support follow-up)."
        )
    else:
        reasons.append(
            "**Recommended Action:** Customer profile aligns with retained accounts; maintain "
            "standard service quality."
        )

    return reasons
