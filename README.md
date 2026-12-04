# Telecom Customer Churn Predictor

An interactive Machine Learning web application built with **Python**, **Scikit-learn**, **Plotly**, and **Streamlit** to predict telecom customer churn, analyze customer retention patterns, and transparently compare classification models.

---

## Project Overview

The **Telecom Customer Churn Predictor** helps identify customers at risk of cancelling their telecom subscription (`churned = 1`) versus staying active (`churned = 0`). Originally developed as a baseline K-Nearest Neighbors (KNN) notebook experiment, the project has been upgraded into a reproducible, leak-free ML training pipeline and a multi-page interactive analytics and prediction dashboard.

---

## Problem Statement

Customer churn is one of the largest revenue drains in subscription businesses. Acquiring a new customer is significantly more expensive than retaining an existing one. By spotting high-risk subscribers early—such as newer customers facing higher monthly bills and frequent support calls—retention teams can intervene with proactive support or plan adjustments before cancellation occurs.

---

## Project Objectives

1. Preserve a clean, reproducible ML workflow using Scikit-learn `Pipeline` (`StandardScaler` + classifier) to eliminate data leakage and training/serving mismatches.
2. Tune KNN hyperparameters via 5-fold Stratified Cross-Validation (`GridSearchCV`) optimizing F1-score, and compare against Logistic Regression and Random Forest on an identical stratified 80/20 split.
3. Select the default production model based on actual evaluation evidence—prioritizing **Recall** and **F1-score** rather than accuracy alone.
4. Deliver a modern, beginner-friendly Streamlit web dashboard for real-time predictions, exploratory data analysis, and model performance inspection.

---

## Technologies Used

- **Language:** Python 3
- **Web Framework:** Streamlit
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`Pipeline`, `StandardScaler`, `LogisticRegression`, `KNeighborsClassifier`, `RandomForestClassifier`, `GridSearchCV`, `StratifiedKFold`)
- **Model Serialization:** Joblib
- **Interactive Visualizations:** Plotly

---

## Dataset Description

- **File:** `data/customers.csv`
- **Records:** `1,000` customer rows (`0` missing values, `0` duplicate rows)
- **Target Variable (`churned`):**
  - `0` — Retained / Stayed: `626` customers (`62.6%`)
  - `1` — Churned: `374` customers (`37.4%`)
- **Additional Column in CSV:** `contract` (`Month-to-month`: `610`, `One year`: `390`) — explored in Data Analytics for context, while the predictive models intentionally preserve the original 3-feature scope.
- **Privacy Note:** Contains only anonymized integer `customer_id` (`1`–`1000`) and numeric/categorical service attributes; no personal names, emails, phone numbers, addresses, or sensitive PII are stored.

---

## Features Used

All models in `train.py` use the following 3 numeric features:

| Feature | Type | Dataset Range | Mean | Correlation with Churn | Meaning |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tenure_months` | Integer | `1` – `71` | `35.49` | `-0.376` | Months the customer has remained subscribed |
| `monthly_charges` | Integer | `301` – `1,499` | `919.42` | `+0.282` | Monthly billing amount |
| `support_calls` | Integer | `0` – `7` | `2.03` | `+0.406` | Number of customer support calls made |

---

## Machine Learning Workflow

1. **Data Loading & Validation (`train.py`):** Verifies required columns and confirms zero missing values.
2. **Stratified Train-Test Split:** `80%` training (`800` rows, `37.38%` churn) and `20%` testing (`200` rows, `37.50%` churn) using `random_state=42` and `stratify=y`.
3. **Leak-Free Preprocessing (`Pipeline`):** Bundles `StandardScaler` inside each classifier `Pipeline` so scaling statistics ($\mu, \sigma$) are fit exclusively on training folds and applied identically at prediction time.
4. **Hyperparameter Tuning (`GridSearchCV`):** Runs 5-fold `StratifiedKFold` CV on the `800`-row training set across `n_neighbors` (`3`–`21`), `weights` (`uniform`, `distance`), and `metric` (`euclidean`, `manhattan`), optimizing **F1-score**.
5. **Evaluation & Serialization:** Evaluates all candidate models on the unseen `200`-row test set and saves trained Pipelines to `model/` using `joblib` along with `model/metrics.json`.

---

## Algorithms Compared

1. **Original KNN (`K=5`, Unstratified Split):** Baseline reproduction of the original notebook workflow.
2. **Baseline KNN (`K=5`, Stratified Split):** Isolates the effect of stratified splitting vs. hyperparameter tuning.
3. **Tuned KNN (`K=19`, `weights='distance'`, `metric='manhattan'`):** Best KNN configuration selected by 5-fold CV F1-score (`71.65%` CV F1).
4. **Logistic Regression (`Pipeline` with `StandardScaler`):** **Selected Default Model** — achieved the highest test **F1-score (`69.50%`)** and **Recall (`65.33%`)**, plus calibrated churn probability outputs.
5. **Random Forest (`n_estimators=200`):** Non-linear tree-ensemble benchmark.

---

## Model Evaluation Table

All stratified models were evaluated on the exact same held-out `200`-customer test set (`125` stayed, `75` churned). Row 1 reproduces the original unstratified split (`116` stayed, `84` churned).

| Model | Split | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (`TN, FP, FN, TP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Original KNN (`K=5`) | Unstratified 80/20 | 73.50% | 72.46% | 59.52% | 65.36% | `97, 19, 34, 50` |
| Baseline KNN (`K=5`) | Stratified 80/20 | 78.50% | 76.67% | 61.33% | 68.15% | `111, 14, 29, 46` |
| Tuned KNN (`K=19`, distance, manhattan) | Stratified 80/20 | 76.50% | 75.00% | 56.00% | 64.12% | `111, 14, 33, 42` |
| **Logistic Regression (Default)** | Stratified 80/20 | **78.50%** | **74.24%** | **65.33%** | **69.50%** | **`108, 17, 26, 49`** |
| Random Forest (`200` trees) | Stratified 80/20 | 73.00% | 69.09% | 50.67% | 58.46% | `108, 17, 37, 38` |

> **Why Logistic Regression is the default:** Although Tuned KNN scored `71.65%` F1 during 5-fold CV, it achieved `64.12%` F1 and `56.00%` recall on the held-out test set. **Logistic Regression** caught the most churners (`49` of `75`, only `26` missed) with the highest F1-score (`69.50%`) and provides calibrated probability estimates. Users can still switch to Baseline KNN or Tuned KNN in the UI for comparison.

---

## Application Screenshots

> *Screenshots will be added after final local/cloud deployment.*
>
> Planned captures:
> - **Home Dashboard:** KPI cards (`1,000` customers, `374` churned, `626` retained, `37.4%` churn rate) and churn split chart.
> - **Customer Prediction:** Interactive prediction form, calibrated probability bar (Logistic Regression), plain-English explanation, and cross-model comparison.
> - **Data Analytics:** Interactive Plotly distributions and feature correlation charts.
> - **Model Performance:** 5-model comparison table and Confusion Matrix heatmap.

---

## Repository Structure

```text
telecom-churn-prediction/
├── app.py                              # Streamlit web application
├── train.py                            # Offline ML training, tuning & evaluation script
├── utils.py                            # Reusable data, validation, and prediction helpers
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Excludes caches, virtual environments, and secrets
├── .streamlit/
│   └── config.toml                     # Minimal light theme configuration
├── data/
│   └── customers.csv                   # Telecom churn dataset (1,000 records)
└── model/
    ├── logistic_regression_model.pkl   # Default Logistic Regression Pipeline
    ├── churn_model.pkl                 # Tuned KNN Pipeline (K=19, distance, manhattan)
    ├── knn_baseline_model.pkl          # Stratified Baseline KNN Pipeline (K=5)
    └── metrics.json                    # Verified evaluation metrics & CV summary
```

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/telecom-churn-prediction.git
   cd telecom-churn-prediction
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Instructions to Run Locally

1. *(Optional)* Re-run the training pipeline to regenerate saved models and `model/metrics.json`:
   ```bash
   python train.py
   ```
2. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## Deployment Instructions (GitHub & Streamlit Community Cloud)

1. **Push the project to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Telecom Customer Churn Predictor"
   git branch -M main
   git remote add origin https://github.com/<your-username>/telecom-churn-prediction.git
   git push -u origin main
   ```
2. **Deploy on Streamlit Community Cloud:**
   - Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
   - Click **New app**.
   - Select your repository (`telecom-churn-prediction`), branch (`main`), and main file path (`app.py`).
   - Click **Deploy!** Streamlit Cloud will install packages from `requirements.txt` and start the application.

---

## Project Limitations

- **Small Sample Size (`1,000` records):** Performance metrics on a `200`-row test split can shift noticeably when a few borderline predictions change.
- **Three-Feature Scope:** Predictive models only use `tenure_months`, `monthly_charges`, and `support_calls`. Additional signals such as `contract` type, payment behavior, or usage trends could improve recall further.
- **Moderate Recall (`65.33%`):** Roughly 1 in 3 churning customers is still missed, so predictions should assist—not replace—human retention teams.
- **Static Training Snapshot:** Saved `.pkl` models do not update automatically with new customer records until `train.py` is re-run.
