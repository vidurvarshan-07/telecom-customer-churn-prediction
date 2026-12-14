"""Telecom Customer Churn Predictor — Streamlit Web Application."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from candidate import customer_frame, load_candidate, log_odds_contributions, predict_candidate
from utils import FEATURE_COLUMNS, compute_dataset_kpis, load_customers_data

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


@st.cache_resource
def get_deployment_candidate():
    return load_candidate()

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
        st.subheader("Project Overview")
        st.markdown(
            "Explore customer churn patterns and try the deployment candidate using tenure, "
            "monthly charges, support calls, and contract type."
        )
        if metrics:
            st.caption(f"{metrics['model_name']} · candidate {metrics['version']}")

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


def format_churn_probability(probability: float) -> str:
    if 0 < probability < 0.001:
        return "<0.1%"
    if 0.999 < probability < 1:
        return ">99.9%"
    return f"{probability:.1%}"


def render_customer_prediction(model, metadata) -> None:
    st.title("Customer Churn Prediction")
    threshold = metadata["threshold"]
    st.caption(f"{metadata['model_name']} · candidate {metadata['version']}")
    st.info(f"Provisional decision threshold: {threshold:.0%}. A score at or above it is classified as likely to churn.")
    with st.form("customer_prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        tenure = c1.number_input("Tenure Months", min_value=0, value=18, step=1)
        charges = c2.number_input("Monthly Charges", min_value=0.01, value=1050.0)
        calls = c3.number_input("Support Calls", min_value=0, value=3, step=1)
        contract = c4.selectbox("Contract Type", metadata["contract_categories"])
        submitted = st.form_submit_button("Predict Churn", type="primary")
    if not submitted:
        return
    try:
        row, warnings = customer_frame({
            "tenure_months": tenure, "monthly_charges": charges,
            "support_calls": calls, "contract": contract,
        }, metadata)
        probability, churn = predict_candidate(model, metadata, row)
        intercept, terms = log_odds_contributions(model, row)
    except (ValueError, TypeError, AttributeError) as exc:
        st.error(f"Prediction unavailable: {exc}")
        return
    for warning in warnings:
        st.warning(warning + " Treat this estimate with caution.")
    c1, c2 = st.columns(2)
    c1.metric("Estimated Churn Probability", format_churn_probability(probability))
    c2.markdown("Classification")
    if churn:
        c2.error("Likely to Churn")
    else:
        c2.success("Likely to Stay")
    st.progress(probability)
    st.caption("This estimate cannot guarantee how an individual customer will behave.")
    st.subheader("How the underlying model scored this profile")
    st.caption(
        "These signed contributions are on the underlying Logistic Regression log-odds scale. "
        "Positive values raise its churn score and negative values lower it. "
        "The sigmoid calibrator maps the total score to a probability separately. "
        "These terms express model associations and cannot establish causation."
    )
    labels = {
        "tenure_months": "Tenure Months", "monthly_charges": "Monthly Charges",
        "support_calls": "Support Calls", "contract": f"Contract Type ({contract})",
    }
    term_table = pd.DataFrame({
        "Feature": [labels[name] for name in terms],
        "Log-odds contribution": list(terms.values()),
    })
    fig = px.bar(term_table, x="Log-odds contribution", y="Feature", orientation="h",
                 color_discrete_sequence=[COLOR_PRIMARY])
    st.plotly_chart(style_plotly_layout(fig, height=310))
    st.caption(
        f"Intercept: {intercept:+.3f} · Underlying score: {intercept + sum(terms.values()):+.3f}. "
        "Numeric contributions are relative to the training means. The contract term is "
        "the sum of the model terms for the encoded contract indicators."
    )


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
        with st.expander("Exploratory Note: Contract Type in Dataset"):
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
                "These are descriptive rates from the dataset."
            )


def render_model_performance(metadata: dict[str, Any]) -> None:
    st.title("Model Performance & Evaluation")
    st.caption(f"{metadata['model_name']} · candidate {metadata['version']}")
    st.warning("The candidate has no independent validation. Training predictions informed method and threshold selection.")
    phase2 = metadata["phase2_training_oof"]
    st.subheader("Phase 2 · Training out-of-fold calibration")
    st.caption(f"Nested cross-validation on {phase2['training_rows']} training customers.")
    st.dataframe(pd.DataFrame.from_dict(phase2["calibration"], orient="index")
                 .rename(columns={"brier_score": "Brier score", "log_loss": "Log loss"}))
    row = phase2["threshold_results"]
    st.write(f"Sigmoid at the provisional {row['threshold']:.0%} threshold")
    st.dataframe(pd.DataFrame([{
        "Precision": f"{row['precision']:.2%}", "Recall": f"{row['recall']:.2%}",
        "F1": f"{row['f1']:.2%}", **{key.upper(): row[key] for key in ("tn", "fp", "fn", "tp")},
    }]), hide_index=True)
    st.subheader("Phase 1 · Uncalibrated training cross-validation")
    st.dataframe(pd.DataFrame([
        {"Metric": name, "Mean": f"{value['mean']:.2%}", "Fold SD": f"{value['std']:.2%}"}
        for name, value in metadata["phase1_training_cv"].items()
    ]), hide_index=True)
    st.subheader("Phase 1 · Uncalibrated historical test")
    st.caption("These metrics describe the Phase 1 uncalibrated model. The historical partition influenced earlier development.")
    historical = metadata["phase1_uncalibrated_historical_test"]
    st.dataframe(pd.DataFrame([{
        key: f"{historical[key]:.2%}" for key in ("accuracy", "precision", "recall", "f1", "roc_auc")
    }]), hide_index=True)


def render_about_page(df: pd.DataFrame) -> None:
    st.title("About This Project")
    with st.container(border=True):
        st.subheader("Telecom Customer Churn Predictor")
        st.markdown(
            "When subscribers leave, telecom teams have to decide where limited retention "
            "resources can make the most difference. This project explores churn patterns and "
            "estimates which customer profiles may benefit from a closer look."
        )

    records, models, tests = st.columns(3)
    with records:
        render_kpi_card("Customer records", f"{len(df):,}", "Telecom dataset", COLOR_STAYED)
    with models:
        render_kpi_card("Model configurations", "6", "Compared on shared training folds", COLOR_STAYED)
    with tests:
        render_kpi_card("Automated tests passed", "7", "Inference and app regression checks", COLOR_STAYED)

    with st.container(border=True):
        st.subheader("Technology stack")
        st.markdown(
            '<div aria-label="Technology stack" style="display:flex; flex-wrap:wrap; gap:.5rem;">'
            + "".join(
                f'<span style="background:#F0FDFA; color:{COLOR_STAYED}; border:1px solid #99F6E4; '
                f'border-radius:999px; padding:.25rem .75rem;">{technology}</span>'
                for technology in ("Python", "Streamlit", "scikit-learn", "pandas", "NumPy",
                                   "Plotly", "Joblib", "unittest")
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    methodology, features = st.columns(2)
    with methodology, st.container(border=True):
        st.subheader("Machine learning methodology")
        st.markdown(
            "- **Inputs:** Tenure, monthly charges, support calls, and contract type. "
            "Pipelines learn scaling and one-hot encoding inside the training folds.\n"
            "- **Model selection:** Five shared stratified training folds compare KNN, "
            "Logistic Regression, and Random Forest with and without contract. Mean F1 "
            "selects the winning configuration.\n"
            "- **Calibration:** Nested training cross-validation compares sigmoid and "
            "isotonic calibration with the original probability estimates. The candidate "
            "uses sigmoid-calibrated Logistic Regression."
        )
    with features, st.container(border=True):
        st.subheader("What you can explore")
        st.markdown(
            "- **Customer Prediction:** Enter a profile to see its estimated churn probability, "
            "classification, and provisional decision threshold.\n"
            "- **Model explanations:** See how the four inputs contribute to the underlying "
            "Logistic Regression score on the log-odds scale.\n"
            "- **Data Analytics and Model Performance:** Explore churn patterns and compare "
            "training cross-validation evidence with historical uncalibrated test results."
        )

    with st.container(border=True):
        st.subheader("About the developer")
        st.markdown(
            "**Vidurvarshan S A** is a B.Tech student at Amrita Vishwa Vidyapeetham, "
            "pursuing AI/ML through the IIT Patna–Masai collaboration. "
            "His interests include AI/ML, Data Science, and Generative AI."
        )
        st.markdown(
            "[GitHub profile](https://github.com/vidurvarshan-07) · "
            "[LinkedIn](https://www.linkedin.com/in/vidurvarshan-sa-737892395) · "
            "[Project repository](https://github.com/vidurvarshan-07/telecom-customer-churn-prediction)"
        )

    st.subheader("Limitations and validation")
    st.info(
        "Independent validation is pending. The project uses a 1,000-record snapshot with "
        "undocumented sampling and prediction horizon. The historical test partition influenced "
        "earlier development, and the provisional cutoff was selected using training predictions. "
        "Treat scores as estimates and feature contributions as model associations. "
        "Validate on fresh customer data before using the candidate for retention decisions."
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
            "Deployment candidate"
        )

    try:
        df = get_dataset()
    except Exception as exc:
        st.error(f"Application could not load dataset: {exc}")
        return

    model = metadata = None
    candidate_error = None
    if page in ("Home Dashboard", "Customer Prediction", "Model Performance"):
        try:
            model, metadata = get_deployment_candidate()
        except Exception as exc:
            candidate_error = str(exc)

    if page == "Home Dashboard":
        render_home_dashboard(df, metadata)
    elif page == "Customer Prediction":
        if model is None:
            st.error(f"Deployment candidate unavailable: {candidate_error}")
        else:
            render_customer_prediction(model, metadata)
    elif page == "Data Analytics":
        render_data_analytics(df)
    elif page == "Model Performance":
        if metadata is None:
            st.error(f"Model performance data unavailable: {candidate_error}")
        else:
            render_model_performance(metadata)
    elif page == "About":
        render_about_page(df)


if __name__ == "__main__":
    main()
