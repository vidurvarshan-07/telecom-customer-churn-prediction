"""Telecom Customer Churn Predictor — Streamlit Web Application."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    FEATURE_COLUMNS,
    MODEL_REGISTRY,
    compute_dataset_kpis,
    explain_prediction_plain_english,
    load_customers_data,
    load_evaluation_metrics,
    load_saved_pipeline,
    run_prediction,
    validate_customer_input,
)

COLOR_STAYED = "#0F766E"
COLOR_CHURNED = "#DC2626"
COLOR_PRIMARY = "#1E3A5F"
COLOR_MUTED = "#64748B"
CHURN_COLOR_MAP = {"Stayed": COLOR_STAYED, "Churned": COLOR_CHURNED}

st.set_page_config(
    page_title="Telecom Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply minimal, modern styling for cards, headers, and spacing."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        .result-card-churn {
            background-color: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 5px solid #DC2626;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }
        .result-card-stay {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            border-left: 5px solid #0F766E;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }
        .info-panel {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_customers_data()


@st.cache_data
def get_metrics() -> dict[str, Any]:
    return load_evaluation_metrics()


@st.cache_resource
def get_model_pipeline(model_key: str) -> Any:
    return load_saved_pipeline(model_key)


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "#0F172A") -> None:
    """Render a clean, responsive dashboard metric card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {accent};">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent minimal styling across all Plotly charts."""
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=48, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1")
    return fig


def render_home_dashboard(df: pd.DataFrame, metrics: dict[str, Any] | None) -> None:
    """Render Section 1: Home Dashboard."""
    st.title("Telecom Customer Churn Predictor")
    st.markdown(
        "Predict whether a telecom customer is likely to cancel their service (**churn**) "
        "or remain subscribed, explore customer behavior patterns, and compare Machine "
        "Learning models transparently."
    )

    kpis = compute_dataset_kpis(df)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Customers",
            f"{kpis['total_customers']:,}",
            "Records in customers.csv",
            COLOR_PRIMARY,
        )
    with c2:
        render_kpi_card(
            "Churned Customers",
            f"{kpis['churned_customers']:,}",
            "Cancelled subscription (1)",
            COLOR_CHURNED,
        )
    with c3:
        render_kpi_card(
            "Customers Retained",
            f"{kpis['retained_customers']:,}",
            "Remained active (0)",
            COLOR_STAYED,
        )
    with c4:
        render_kpi_card(
            "Overall Churn Rate",
            f"{kpis['churn_rate_pct']:.1f}%",
            f"{kpis['churned_customers']} of {kpis['total_customers']} customers",
            COLOR_CHURNED,
        )

    st.markdown("---")
    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        st.subheader("Project Overview & Model Selection")
        st.markdown(
            """
            Customer churn occurs when subscribers leave for a competitor or cancel their plan.
            Because acquiring a new customer costs significantly more than retaining an existing
            one, early churn prediction helps telecom teams offer timely retention support.

            **Default Prediction Model — Logistic Regression:**
            While this project started with K-Nearest Neighbors (KNN), disciplined evaluation
            on the stratified 20% test set (`200` customers) showed that **Logistic Regression**
            achieved the highest **F1-score (`69.50%`)** and highest **Recall (`65.33%`)**,
            identifying `49` of `75` churners compared to `42` for Tuned KNN and `46` for
            Baseline KNN. It also outputs calibrated churn probabilities. You can still switch
            between **Logistic Regression**, **Baseline KNN**, and **Tuned KNN** on the
            prediction page to compare them directly.
            """
        )

        st.markdown("**Core Input Features Used by the Models:**")
        st.markdown(
            "- `tenure_months`: How many months the customer has stayed (`1`–`71` in dataset)\n"
            "- `monthly_charges`: Monthly bill amount (`301`–`1,499` in dataset)\n"
            "- `support_calls`: Number of customer support calls made (`0`–`7` in dataset)"
        )

    with right_col:
        st.subheader("Retention vs. Churn Split")
        counts_df = (
            df["churn_label"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Customers")
        )
        fig = px.pie(
            counts_df,
            names="Status",
            values="Customers",
            hole=0.55,
            color="Status",
            color_discrete_map=CHURN_COLOR_MAP,
        )
        fig.update_traces(textinfo="label+percent+value", textposition="inside")
        style_plotly_layout(fig, height=330)
        st.plotly_chart(fig)

    if metrics is not None:
        lr = metrics["comparisons"]["logistic_regression"]
        st.info(
            f"Active Default Model: **Logistic Regression Pipeline** (`StandardScaler` + "
            f"`LogisticRegression`) — Test Accuracy: **{lr['accuracy']*100:.2f}%** | "
            f"Precision: **{lr['precision']*100:.2f}%** | "
            f"Recall: **{lr['recall']*100:.2f}%** | "
            f"F1-score: **{lr['f1_score']*100:.2f}%**."
        )


def render_customer_prediction(df: pd.DataFrame) -> None:
    """Render Section 2: Interactive Customer Churn Prediction."""
    st.title("Customer Churn Prediction")
    st.markdown(
        "Enter a customer's profile below to predict whether they are **Likely to Churn** "
        "or **Likely to Stay**, and optionally compare Logistic Regression against KNN."
    )

    model_keys = list(MODEL_REGISTRY.keys())
    selected_key = st.selectbox(
        "Select Prediction Model",
        options=model_keys,
        index=0,
        format_func=lambda k: MODEL_REGISTRY[k]["label"],
    )
    st.caption(MODEL_REGISTRY[selected_key]["description"])

    try:
        pipeline = get_model_pipeline(selected_key)
    except Exception as exc:
        st.error(f"Could not load the selected model pipeline: {exc}")
        return

    with st.form("customer_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure_months = st.number_input(
                "Tenure Months",
                min_value=0,
                max_value=120,
                value=18,
                step=1,
                help="Number of months the customer has been subscribed (dataset range: 1–71).",
            )
        with col2:
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=1.0,
                max_value=10000.0,
                value=1050.0,
                step=10.0,
                help="Customer's monthly bill amount (dataset range: 301–1,499).",
            )
        with col3:
            support_calls = st.number_input(
                "Support Calls",
                min_value=0,
                max_value=50,
                value=3,
                step=1,
                help="Number of support calls placed by the customer (dataset range: 0–7).",
            )

        submitted = st.form_submit_button("Predict Churn", type="primary")

    if not submitted:
        st.info(
            "Adjust the values above and click **Predict Churn** to see the prediction, "
            "plain-language explanation, and cross-model comparison."
        )
        return

    is_valid, errors, warnings, input_df = validate_customer_input(
        tenure_months, monthly_charges, support_calls
    )
    if not is_valid or input_df is None:
        for err in errors:
            st.error(err)
        return

    for warn in warnings:
        st.warning(warn)

    try:
        result = run_prediction(pipeline, selected_key, input_df)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    is_churn = result["prediction"] == 1
    card_class = "result-card-churn" if is_churn else "result-card-stay"
    badge_color = COLOR_CHURNED if is_churn else COLOR_STAYED

    st.markdown(
        f"""
        <div class="{card_class}">
            <div style="font-size:0.85rem; font-weight:600; color:#475569; text-transform:uppercase;">
                Prediction ({MODEL_REGISTRY[selected_key]['short_name']})
            </div>
            <div style="font-size:1.75rem; font-weight:700; color:{badge_color}; margin-top:0.2rem;">
                {result['label']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result["supports_calibrated_proba"] and result["churn_probability"] is not None:
        churn_pct = result["churn_probability"] * 100.0
        stay_pct = result["stay_probability"] * 100.0
        p1, p2 = st.columns(2)
        with p1:
            st.metric("Estimated Churn Probability", f"{churn_pct:.1f}%")
        with p2:
            st.metric("Estimated Retention Probability", f"{stay_pct:.1f}%")
        st.progress(min(max(result["churn_probability"], 0.0), 1.0))
        st.caption(
            "Probability is computed directly by the Logistic Regression pipeline "
            "using scaled features."
        )
    else:
        st.info(
            "**Probability Note:** Calibrated probability is not displayed for KNN models "
            "because KNN classifies by voting among nearest neighbors rather than modeling "
            "calibrated probabilities. Switch to **Logistic Regression** to view probability estimates."
        )

    st.subheader("Why Did the Model Make This Prediction?")
    for bullet in explain_prediction_plain_english(input_df, df, result["prediction"]):
        st.markdown(f"- {bullet}")

    with st.expander("Compare Predictions Across All Saved Models (Logistic Regression vs. KNN)"):
        comparison_rows = []
        for key, meta in MODEL_REGISTRY.items():
            try:
                m_pipe = get_model_pipeline(key)
                m_res = run_prediction(m_pipe, key, input_df)
                prob_text = (
                    f"{m_res['churn_probability']*100:.1f}% churn prob."
                    if m_res["supports_calibrated_proba"] and m_res["churn_probability"] is not None
                    else "Neighbor vote (no calibrated prob.)"
                )
                comparison_rows.append(
                    {
                        "Model": meta["short_name"],
                        "Prediction": m_res["label"],
                        "Probability Support": prob_text,
                    }
                )
            except Exception as exc:
                comparison_rows.append(
                    {
                        "Model": meta["short_name"],
                        "Prediction": f"Unavailable ({exc})",
                        "Probability Support": "—",
                    }
                )
        st.dataframe(pd.DataFrame(comparison_rows), hide_index=True)


def render_data_analytics(df: pd.DataFrame) -> None:
    """Render Section 3: Interactive Plotly Data Analytics."""
    st.title("Data Analytics Dashboard")
    st.markdown(
        "Explore distributions and feature relationships in `customers.csv` (`1,000` records). "
        "Hover over charts for exact values."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("1. Churn Distribution")
        counts = (
            df["churn_label"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Count")
        )
        counts["Percentage"] = (counts["Count"] / len(df) * 100).round(1)
        fig_churn = px.bar(
            counts,
            x="Status",
            y="Count",
            color="Status",
            color_discrete_map=CHURN_COLOR_MAP,
            text=counts.apply(lambda r: f"{r['Count']} ({r['Percentage']}%)", axis=1),
        )
        fig_churn.update_traces(textposition="outside")
        fig_churn.update_layout(showlegend=False, yaxis_range=[0, counts["Count"].max() * 1.15])
        style_plotly_layout(fig_churn, height=360)
        st.plotly_chart(fig_churn)

    with col_b:
        st.subheader("2. Support Calls vs. Churn Rate")
        sc_summary = (
            df.groupby("support_calls", as_index=False)
            .agg(customers=("churned", "count"), churn_rate=("churned", "mean"))
        )
        sc_summary["churn_rate_pct"] = (sc_summary["churn_rate"] * 100).round(1)
        fig_sc = px.bar(
            sc_summary,
            x="support_calls",
            y="churn_rate_pct",
            text="churn_rate_pct",
            hover_data=["customers"],
            labels={"support_calls": "Support Calls", "churn_rate_pct": "Churn Rate (%)"},
            color="churn_rate_pct",
            color_continuous_scale=["#0F766E", "#F59E0B", "#DC2626"],
        )
        fig_sc.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_sc.update_layout(coloraxis_showscale=False, yaxis_range=[0, 115])
        style_plotly_layout(fig_sc, height=360)
        st.plotly_chart(fig_sc)

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("3. Tenure Distribution by Churn")
        fig_tenure = px.histogram(
            df,
            x="tenure_months",
            color="churn_label",
            barmode="overlay",
            nbins=20,
            opacity=0.68,
            color_discrete_map=CHURN_COLOR_MAP,
            labels={"tenure_months": "Tenure (Months)", "churn_label": "Status"},
        )
        style_plotly_layout(fig_tenure, height=360)
        st.plotly_chart(fig_tenure)

    with col_d:
        st.subheader("4. Monthly Charges Distribution by Churn")
        fig_charges = px.histogram(
            df,
            x="monthly_charges",
            color="churn_label",
            barmode="overlay",
            nbins=20,
            opacity=0.68,
            color_discrete_map=CHURN_COLOR_MAP,
            labels={"monthly_charges": "Monthly Charges", "churn_label": "Status"},
        )
        style_plotly_layout(fig_charges, height=360)
        st.plotly_chart(fig_charges)

    st.subheader("5. Support Calls Distribution & Feature Relationships")
    col_e, col_f = st.columns(2)

    with col_e:
        sc_dist = (
            df.groupby(["support_calls", "churn_label"], as_index=False)
            .size()
            .rename(columns={"size": "Customers"})
        )
        fig_sc_dist = px.bar(
            sc_dist,
            x="support_calls",
            y="Customers",
            color="churn_label",
            barmode="group",
            color_discrete_map=CHURN_COLOR_MAP,
            labels={"support_calls": "Support Calls", "churn_label": "Status"},
            title="Customer Count by Support Calls & Churn",
        )
        style_plotly_layout(fig_sc_dist, height=360)
        st.plotly_chart(fig_sc_dist)

    with col_f:
        corr_cols = FEATURE_COLUMNS + ["churned"]
        corr_matrix = df[corr_cols].corr().round(3)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Matrix (Features & Target)",
        )
        style_plotly_layout(fig_corr, height=360)
        st.plotly_chart(fig_corr)

    st.subheader("6. Interactive Feature Relationship Explorer")
    f1, f2 = st.columns(2)
    with f1:
        x_feat = st.selectbox("X-Axis Feature", FEATURE_COLUMNS, index=0)
    with f2:
        y_feat = st.selectbox("Y-Axis Feature", FEATURE_COLUMNS, index=1)

    fig_scatter = px.scatter(
        df,
        x=x_feat,
        y=y_feat,
        color="churn_label",
        color_discrete_map=CHURN_COLOR_MAP,
        opacity=0.72,
        hover_data=FEATURE_COLUMNS,
        labels={"churn_label": "Status"},
        title=f"{x_feat} vs. {y_feat} by Churn Status",
    )
    style_plotly_layout(fig_scatter, height=420)
    st.plotly_chart(fig_scatter)

    if "contract" in df.columns:
        with st.expander("Exploratory Note: Contract Type in Dataset (Not Used as Model Input)"):
            contract_df = (
                df.groupby(["contract", "churn_label"], as_index=False)
                .size()
                .rename(columns={"size": "Customers"})
            )
            fig_contract = px.bar(
                contract_df,
                x="contract",
                y="Customers",
                color="churn_label",
                barmode="group",
                color_discrete_map=CHURN_COLOR_MAP,
                labels={"contract": "Contract Type", "churn_label": "Status"},
            )
            style_plotly_layout(fig_contract, height=320)
            st.plotly_chart(fig_contract)
            st.caption(
                "Month-to-month customers churned at 46.6% vs. 23.1% for One year contracts. "
                "To stay faithful to the original 3-feature scope, the predictive models use "
                "only tenure_months, monthly_charges, and support_calls."
            )


def render_model_performance(metrics: dict[str, Any]) -> None:
    """Render Section 4: Model Performance Comparison & Confusion Matrix."""
    st.title("Model Performance & Evaluation")
    st.markdown(
        "Transparent comparison of the original baseline, improved KNN models, "
        "Logistic Regression, and Random Forest evaluated on the **200-customer test set**."
    )

    st.success(
        f"**Default Model Selection — {metrics['default_model_name']}:** "
        f"{metrics['selection_rationale']}"
    )
    st.caption(
        "Note: Although 5-fold cross-validation selected K=19 (distance weighting, Manhattan) "
        "for Tuned KNN (71.65% CV F1), its held-out test F1-score was 64.12% (56.00% recall), "
        "which is lower than Logistic Regression (69.50% F1, 65.33% recall) and Baseline KNN "
        "(68.15% F1, 61.33% recall). Therefore, Logistic Regression is used as the default model."
    )

    models_map = {
        "Original KNN (K=5, Unstratified)": metrics["original_baseline"],
        "Baseline KNN (K=5, Stratified)": metrics["stratified_baseline_knn"],
        "Tuned KNN (K=19, Stratified)": metrics["tuned_knn"],
        "Logistic Regression (Stratified) [Default]": metrics["comparisons"]["logistic_regression"],
        "Random Forest (Stratified)": metrics["comparisons"]["random_forest"],
    }

    rows = []
    for name, m in models_map.items():
        cm = m["confusion_matrix"]
        rows.append(
            {
                "Model": name,
                "Split": m["split_type"],
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision"] * 100, 2),
                "Recall (%)": round(m["recall"] * 100, 2),
                "F1-Score (%)": round(m["f1_score"] * 100, 2),
                "Missed Churners (FN)": cm["fn"],
            }
        )
    comp_df = pd.DataFrame(rows)
    st.subheader("1. Model Comparison Table")
    st.dataframe(comp_df, hide_index=True)

    melted = comp_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"],
        var_name="Metric",
        value_name="Score (%)",
    )
    fig_comp = px.bar(
        melted,
        x="Model",
        y="Score (%)",
        color="Metric",
        barmode="group",
        title="Metric Comparison Across Models (%)",
    )
    fig_comp.update_layout(yaxis_range=[0, 100])
    style_plotly_layout(fig_comp, height=400)
    st.plotly_chart(fig_comp)

    st.subheader("2. Confusion Matrix & Metric Breakdown")
    chosen_name = st.selectbox(
        "Inspect Confusion Matrix for:",
        options=list(models_map.keys()),
        index=3,
    )
    chosen_m = models_map[chosen_name]
    cm = chosen_m["confusion_matrix"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{chosen_m['accuracy']*100:.2f}%")
    m2.metric("Precision", f"{chosen_m['precision']*100:.2f}%")
    m3.metric("Recall", f"{chosen_m['recall']*100:.2f}%")
    m4.metric("F1-Score", f"{chosen_m['f1_score']*100:.2f}%")

    cm_left, cm_right = st.columns([1.1, 1])
    with cm_left:
        z = np.array(cm["matrix"])
        fig_cm = px.imshow(
            z,
            x=["Predicted: Stayed (0)", "Predicted: Churned (1)"],
            y=["Actual: Stayed (0)", "Actual: Churned (1)"],
            text_auto=True,
            color_continuous_scale="Teal",
            title=f"Confusion Matrix — {chosen_name}",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        style_plotly_layout(fig_cm, height=340)
        st.plotly_chart(fig_cm)

    with cm_right:
        st.markdown("**What These Numbers Mean:**")
        st.markdown(
            f"- **True Negatives (`{cm['tn']}`):** Stayed customers correctly predicted to stay.\n"
            f"- **False Positives (`{cm['fp']}`):** Stayed customers flagged as churn risk (false alarms).\n"
            f"- **False Negatives (`{cm['fn']}`):** Actual churners the model missed.\n"
            f"- **True Positives (`{cm['tp']}`):** Actual churners correctly caught by the model."
        )
        st.markdown(
            """
            **Metric Definitions in Plain English:**
            - **Accuracy:** Overall percentage of correct predictions.
            - **Precision:** Out of customers predicted to churn, how many actually churned.
            - **Recall:** Out of all customers who actually churned, how many we caught
              *(crucial in telecom so retention offers reach at-risk customers)*.
            - **F1-Score:** Harmonic balance between Precision and Recall.
            """
        )

    with st.expander("View Top 5 KNN Cross-Validation Configurations (Training Set Only)"):
        cv_table = pd.DataFrame(metrics["top_cv_configs"]).rename(
            columns={
                "n_neighbors": "K (Neighbors)",
                "weights": "Weights",
                "metric": "Distance Metric",
                "cv_f1": "CV F1",
                "cv_recall": "CV Recall",
                "cv_precision": "CV Precision",
                "cv_accuracy": "CV Accuracy",
            }
        )
        for col in ["CV F1", "CV Recall", "CV Precision", "CV Accuracy"]:
            cv_table[col] = (cv_table[col] * 100).round(2)
        st.dataframe(cv_table, hide_index=True)
        st.caption(
            "Cross-validation was performed strictly on the 800-row training set so the "
            "200-row test set remained completely unseen during hyperparameter selection."
        )


def render_about_page(df: pd.DataFrame) -> None:
    """Render Section 5: About Project."""
    st.title("About This Project")

    st.subheader("1. Problem Statement")
    st.markdown(
        "In the telecom industry, **customer churn** happens when subscribers cancel their "
        "service. Retaining an existing subscriber is much cheaper than acquiring a new one, "
        "so predicting churn early allows companies to intervene proactively with targeted support "
        "or plan adjustments."
    )

    st.subheader("2. Dataset & Selected Features")
    st.markdown(
        f"The application uses `customers.csv` containing **{len(df):,} customer records** "
        f"with zero missing values (`62.6%` stayed, `37.4%` churned). The ML models use the "
        "original three numeric features:"
    )
    st.markdown(
        "- **`tenure_months`:** Months with the provider (strong negative link to churn: newer users leave more often).\n"
        "- **`monthly_charges`:** Monthly bill amount (higher bills increase churn risk).\n"
        "- **`support_calls`:** Number of support calls made (strongest positive link to churn)."
    )

    st.subheader("3. Algorithms & Why Logistic Regression Is Default")
    st.markdown(
        """
        - **Logistic Regression (Default):** Fits a weighted linear boundary on standardized
          features and passes the score through a sigmoid curve to output calibrated churn
          probabilities. It achieved the best test F1-score (**69.50%**) and recall (**65.33%**).
        - **K-Nearest Neighbors (KNN):** Predicts a customer's label by looking at the `K` most
          similar training customers after `StandardScaler` normalization. Kept for direct
          comparison (`Baseline K=5` and `GridSearchCV-tuned K=19`).
        - **Random Forest:** An ensemble of decision trees tested as a non-linear benchmark
          (`58.46%` test F1-score on these 3 features).
        """
    )

    st.subheader("4. Machine Learning Workflow")
    st.markdown(
        """
        1. **Stratified Split (`80/20`, `random_state=42`):** Preserves the `37.4%` churn ratio in both train (`800`) and test (`200`) sets.
        2. **Scikit-learn `Pipeline`:** Bundles `StandardScaler` + classifier so test and production inputs are always scaled using training statistics only (preventing data leakage).
        3. **Cross-Validation (`GridSearchCV`):** Tunes KNN hyperparameters on training folds only, optimizing F1-score.
        4. **Serialization (`Joblib`):** Saves trained Pipelines once (`train.py`) so the web app loads them instantly without retraining.
        """
    )

    st.subheader("5. Project Limitations")
    st.markdown(
        """
        - **Small dataset size (`1,000` rows):** Results on a `200`-row test set can shift by several percentage points when a handful of borderline cases change.
        - **Limited feature set (`3` features):** Adding features such as `contract` type, service quality metrics, or payment history could improve recall further.
        - **Moderate recall (`65.33%`):** Even the best model misses roughly 1 in 3 churners, so predictions should support—not replace—human judgment.
        - **Static snapshot:** Models do not learn automatically from new data until `train.py` is re-run on updated records.
        """
    )


def main() -> None:
    inject_custom_css()

    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Go to",
            options=[
                "Home Dashboard",
                "Customer Prediction",
                "Data Analytics",
                "Model Performance",
                "About",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption(
            "**Telecom Customer Churn Predictor**\n\n"
            "Default Model: Logistic Regression\n"
            "Dataset: `customers.csv` (1,000 rows)"
        )

    try:
        df = get_dataset()
    except Exception as exc:
        st.error(f"Application could not load dataset: {exc}")
        return

    metrics: dict[str, Any] | None = None
    metrics_error: str | None = None
    try:
        metrics = get_metrics()
    except Exception as exc:
        metrics_error = str(exc)

    if page == "Home Dashboard":
        render_home_dashboard(df, metrics)
    elif page == "Customer Prediction":
        render_customer_prediction(df)
    elif page == "Data Analytics":
        render_data_analytics(df)
    elif page == "Model Performance":
        if metrics is None:
            st.error(f"Model performance data unavailable: {metrics_error}")
        else:
            render_model_performance(metrics)
    elif page == "About":
        render_about_page(df)


if __name__ == "__main__":
    main()
