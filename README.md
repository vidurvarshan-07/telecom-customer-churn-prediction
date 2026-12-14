# Telecom Customer Churn Prediction

A Streamlit project for exploring customer churn and estimating which subscribers may leave. The business question is how a telecom team could prioritize retention outreach when contact capacity is limited. The app shows an estimated probability, a threshold-based classification and an explanation of the underlying model score.

The current app runs a **deployment candidate**, version **v1**. It has local verification and training cross-validation evidence. Independent validation is pending.

The project owner verified that the bundled dataset may be used and published for this portfolio project. This confirmation applies to this release and does not grant a general-purpose data license. Source and collection details remain undocumented here.

## Dataset

The local snapshot in `data/customers.csv` contains 1,000 records and six columns. There are 374 positive labels and 626 negative labels. The observation date, prediction horizon and sampling process are undocumented.

- `customer_id` is a record identifier and is excluded from every model.
- `tenure_months`, `monthly_charges` and `support_calls` are numeric predictors.
- `contract` is categorical. The two observed values are `Month-to-month` and `One year`.
- `churned` is the binary target, with 1 indicating churn.

The local EDA notebook and report document distributions and subgroup differences. Those associations cannot establish causation.

## Application architecture

- `app.py` provides Home, Customer Prediction, Data Analytics, Model Performance and About pages.
- `utils.py` loads the dataset and supports dashboard summaries. Its legacy inference helpers remain available locally.
- `candidate.py` verifies and loads the candidate, validates inputs, maps probabilities using the fitted class labels and computes explanations.
- `model/candidates/v1/sigmoid.joblib` and `metadata.json` form the candidate bundle. The metadata carries the model and dataset hashes, feature schema, dependency versions, cutoff, training reference ranges and evaluation evidence.
- `test_candidate.py` covers the release workflow. `.streamlit/config.toml` defines the theme and server defaults.

The app reads the candidate bundle at runtime and uses the CSV for its dashboard. The training scripts are optional for deployment. Legacy artifacts, notebook outputs and experiment runs are kept separately from the release snapshot. The candidate metadata records the original Phase 1 and Phase 2 source run IDs.

## Phase 1 — model selection

A fixed stratified 80/20 split (`random_state=42`) produced 800 training and 200 historical test records. All six configurations shared the same five shuffled stratified training folds. Numeric features were standardized for KNN and Logistic Regression and passed through for Random Forest. The contract-enabled variants used a `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")`. Learned transformations were fitted inside each pipeline and CV fold.

Grid search compared KNN neighborhood size, weights and distance metric, Logistic Regression regularization and class weighting, and Random Forest depth, leaf size and feature sampling. The highest mean training CV F1 determined the winner. The historical test partition was scored after selection.

Scores are **mean ± fold standard deviation**, in percentage points. The local Phase 1 evaluation JSON records the complete grids and estimator parameters.

| Model | Contract | F1 | Accuracy | Precision | Recall | ROC-AUC | Best tuned parameters |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| KNN | No | 71.65 ± 3.03 | 80.38 ± 1.84 | 77.86 ± 3.67 | 66.54 ± 4.45 | 84.53 ± 1.75 | 19 neighbors, distance, Manhattan |
| KNN | Yes | 76.59 ± 2.10 | 83.38 ± 1.88 | 81.39 ± 5.44 | 72.56 ± 2.39 | 89.05 ± 2.93 | 19 neighbors, distance, Manhattan |
| Logistic Regression | No | 74.83 ± 1.69 | 80.00 ± 1.31 | 70.70 ± 2.23 | 79.59 ± 3.14 | 87.83 ± 1.88 | C=0.01, balanced |
| **Logistic Regression** | **Yes** | **79.23 ± 3.43** | 83.62 ± 2.63 | 75.39 ± 3.79 | 83.59 ± 4.14 | 91.50 ± 1.85 | C=100, balanced |
| Random Forest | No | 71.60 ± 2.11 | 79.62 ± 1.02 | 74.67 ± 1.56 | 68.88 ± 3.64 | 84.27 ± 2.16 | depth unlimited, all features, leaf size 4 |
| Random Forest | Yes | 77.05 ± 3.37 | 84.00 ± 2.33 | 83.16 ± 4.65 | 71.89 ± 3.58 | 89.35 ± 2.50 | depth 5, sqrt features, leaf size 8 |

Both forests used 200 trees. Adding contract raised mean CV F1 in all three model families on this snapshot.

## Phase 2 — calibration and threshold

Calibration compared the fixed Phase 1 winner against sigmoid and isotonic calibration on five shared outer training folds. Each calibrator was fitted using predictions from five inner folds within the outer training partition. The historical test rows were excluded. Lower Brier score and log loss are better.

| Method | Training OOF Brier score | Training OOF log loss |
| --- | ---: | ---: |
| Uncalibrated | 0.11650 | 0.36270 |
| **Sigmoid** | **0.11015** | **0.34855** |
| Isotonic | 0.11317 | 0.47751 |

Sigmoid had the lowest pooled out-of-fold log loss and Brier score. The threshold sweep used training out-of-fold predictions, from 0.10 to 0.90 in steps of 0.01. For sigmoid, 0.38 maximized F1 on that grid. Moving from 0.50 to 0.38 raised recall from 76.25% to 83.28% while reducing precision from 80.85% to 75.45%. The cutoff is provisional. It was selected for F1, and the hypothetical retention-cost scenarios in the local study do not establish a business-optimal threshold.

## Phase 3 — candidate and explanation

Candidate v1 uses the sigmoid-calibrated Logistic Regression refit on the training partition with all four inputs. A score at or above **0.38** triggers the likely-to-churn label. The UI displays the estimated probability separately and warns on values outside per-feature training ranges. Probability formatting preserves the scores used for classification.

For explanations, the app multiplies each transformed feature by its fitted Logistic Regression coefficient and sums the contract indicator terms. The terms plus the intercept reconstruct the underlying model’s log-odds score. Sigmoid calibration maps that score to an estimated probability separately. The contributions describe model associations on the log-odds scale and cannot establish causal effects.

## Evaluation by model version

Confusion counts below are ordered TN, FP, FN, TP. The two historical test rows describe different uncalibrated models. Phase 2 scores come from training out-of-fold predictions.

| Model and evaluation partition | Accuracy | Precision | Recall | F1 | ROC-AUC | Counts |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legacy three-feature Logistic Regression, historical test | 78.50% | 74.24% | 65.33% | 69.50% | — | 108, 17, 26, 49 |
| Phase 1 four-feature uncalibrated Logistic Regression, historical test | 81.50% | 77.94% | 70.67% | 74.13% | 89.43% | 110, 15, 22, 53 |
| Phase 2 four-feature sigmoid Logistic Regression at 0.38, training OOF | — | 75.45% | 83.28% | 79.17% | — | 420, 81, 50, 249 |

The historical test partition influenced earlier development. Candidate v1 has no independent test result. Its Phase 2 evidence describes predictions made during cross-validation, before the final refit, and helped select both calibration and cutoff.

## Run locally

Use Python **3.14**. The verified Windows environment used Python **3.14.6** with the versions in `requirements.txt`. Run these commands from the project root in an activated virtual environment with an authorized local dataset and the trusted candidate bundle in place.

```sh
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the localhost URL printed by Streamlit. The loader requires the metadata’s exact scikit-learn version and verifies the artifact checksum. Load joblib files only from trusted sources.

### Automated tests

```sh
python -B -m unittest discover -v
git diff --check
```

The tests use the candidate bundle and local CSV. They cover preprocessing, inference, threshold boundaries, artifact failures, probability formatting, explanation arithmetic and Streamlit flows.

## Limitations and future work

- Sampling, prediction horizon and representativeness are unverified. Validate on fresh, time-appropriate data before operational use.
- Phase 2 reused training out-of-fold evidence to choose the calibration method and cutoff. These results may overstate how well the chosen settings generalize.
- Per-feature range warnings cannot detect unusual feature combinations. Review drift, calibration and relevant subgroup behavior on new data.
- Set the operational threshold using measured outreach costs, capacity and intervention outcomes. Estimated probabilities do not guarantee individual behavior.

## Release and Streamlit Cloud checklist

1. Review the release file list and confirm the scope of any reuse license before tagging a release. The original Git history includes legacy artifacts.
2. Smoke-test a clean Linux Python 3.14 environment with the pinned dependencies. Run the tests and launch the app from the release files.
3. Select the approved GitHub repo and branch, entrypoint `app.py`, and Python 3.14 in Community Cloud Advanced settings. Use the root `requirements.txt`. Verify the prediction, analytics and evaluation pages and review startup logs. See [Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [dependency setup](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Reproduce the candidate

Use the matching Python and dependency versions. Run the following from the repository root. Replace the example run paths with the directories printed by the preceding commands.

```sh
python -m pip install -r requirements-training.txt
python train_experimental.py
python train_calibration.py experiments/phase1-RUN_ID
python build_candidate.py experiments/phase1-RUN_ID experiments/phase2-RUN_ID --output experiments/reproduced-v1
```

These commands retrain models and create new local run directories. The packaging command copies the selected Phase 2 sigmoid artifact and compiles its metadata into a new directory. It refuses to overwrite an existing bundle.
