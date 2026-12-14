"""Compare phase-one churn pipelines and save an isolated experiment run."""

import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from candidate import NUMERIC
from utils import BASE_DIR, DATA_PATH as DEFAULT_DATA_PATH

FEATURE_COLUMNS = list(NUMERIC)
TARGET_COLUMN = "churned"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CONTRACT = "contract"
SCORING = {
    "f1": "f1", "accuracy": "accuracy", "precision": "precision",
    "recall": "recall", "roc_auc": "roc_auc",
}


def main() -> None:
    data = DEFAULT_DATA_PATH.read_bytes()
    df = pd.read_csv(io.BytesIO(data))
    features = [*FEATURE_COLUMNS, CONTRACT]
    if df[features + [TARGET_COLUMN]].isna().any().any():
        raise ValueError("Experiment requires complete feature and target values.")
    if set(df[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("Expected both binary target classes, 0 and 1.")
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[TARGET_COLUMN], test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=df[TARGET_COLUMN],
    )
    folds = list(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE,
    ).split(X_train, y_train))
    candidates = {
        "knn": (KNeighborsClassifier(), {
            "n_neighbors": list(range(3, 22, 2)),
            "weights": ["uniform", "distance"], "metric": ["euclidean", "manhattan"],
        }),
        "logistic_regression": (LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), {
            "C": [0.01, 0.1, 1, 10, 100], "class_weight": [None, "balanced"],
        }),
        "random_forest": (RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE), {
            "max_depth": [None, 5, 10], "min_samples_leaf": [1, 4, 8],
            "max_features": ["sqrt", 1.0],
        }),
    }
    fitted = {}
    results = {}
    for family, (estimator, grid) in candidates.items():
        for with_contract in (False, True):
            key = f"{family}_{'with' if with_contract else 'without'}_contract"
            columns = features if with_contract else FEATURE_COLUMNS
            numeric = "passthrough" if family == "random_forest" else StandardScaler()
            transformers = [("numeric", numeric, FEATURE_COLUMNS)]
            if with_contract:
                transformers.append(("contract", OneHotEncoder(handle_unknown="ignore"), [CONTRACT]))
            pipeline = Pipeline([
                ("preprocess", ColumnTransformer(transformers)),
                ("classifier", estimator),
            ])
            search = GridSearchCV(
                pipeline, {f"classifier__{name}": values for name, values in grid.items()},
                scoring=SCORING, refit="f1", cv=folds, n_jobs=2, error_score="raise",
            )
            search.fit(X_train[columns], y_train)
            fitted[key] = search.best_estimator_
            results[key] = {
                "feature_schema": [{"name": name, "dtype": str(X_train[name].dtype)} for name in columns],
                "search_grid": grid,
                "best_hyperparameters": {
                    name.removeprefix("classifier__"): value for name, value in search.best_params_.items()
                },
                "fitted_classifier_parameters": search.best_estimator_["classifier"].get_params(),
                "cv": {
                    metric: {
                        stat: float(search.cv_results_[f"{stat}_test_{metric}"][search.best_index_])
                        for stat in ("mean", "std")
                    }
                    for metric in SCORING
                },
            }
            print(f"{key}: CV F1 {search.best_score_:.6f}", flush=True)

    winner = max(results, key=lambda key: results[key]["cv"]["f1"]["mean"])
    selected = fitted[winner]
    held_out = X_test[list(selected.feature_names_in_)]
    predictions = selected.predict(held_out)
    positive_index = list(selected.classes_).index(1)
    scores = selected.predict_proba(held_out)[:, positive_index]
    test = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }
    metadata = {
        "dataset": {"path": str(DEFAULT_DATA_PATH.relative_to(BASE_DIR)),
                    "sha256": hashlib.sha256(data).hexdigest(), "target": TARGET_COLUMN},
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("scikit-learn", "pandas", "numpy", "scipy", "joblib")
        }},
        "selection": {
            "test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratified": True,
            "train_records": len(X_train), "test_records": len(X_test),
            "cv": "Same five shuffled stratified folds on the training partition for all searches.",
            "rule": "Highest mean CV F1. Grid order breaks within-grid ties; configuration order breaks cross-grid ties.",
            "test_limitation": "This historical partition previously influenced project development and is not independent external validation.",
            "roc_auc_scores": "Positive-class predict_proba scores; calibration was not assessed.",
        },
        "configurations": results,
        "selected_configuration": winner,
        "selected_test_metrics": test,
    }
    run_dir = BASE_DIR / "experiments" / f"phase1-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    for key, pipeline in fitted.items():
        joblib.dump(pipeline, run_dir / f"{key}.joblib")
    (run_dir / "evaluation.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Selected {winner}. Results: {run_dir / 'evaluation.json'}")


if __name__ == "__main__":
    main()
