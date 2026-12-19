"""Interactive Streamlit dashboard for the Credit Scoring Model project."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (  # noqa: E402
    ENGINEERED_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET_COLUMN,
    engineer_features,
)
from src.generate_dataset import HOME_OWNERSHIP_LEVELS, LOAN_PURPOSES, LOAN_TERMS  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "credit_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
METADATA_PATH = MODELS_DIR / "metadata.json"

MODEL_COLORS = {
    "Logistic Regression": "#60A5FA",
    "Decision Tree": "#FBBF24",
    "Random Forest": "#34D399",
}

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "Strong applicant": {
        "age": 41,
        "annual_income": 105000,
        "employment_years": 9.5,
        "home_ownership": "MORTGAGE",
        "loan_purpose": "HOME_IMPROVEMENT",
        "loan_amount": 16000,
        "loan_term_months": 36,
        "interest_rate": 7.4,
        "total_existing_debt": 18000,
        "monthly_debt_payment": 620,
        "credit_limit": 42000,
        "credit_balance": 5800,
        "credit_history_years": 15.0,
        "num_open_accounts": 7,
        "num_credit_inquiries_6m": 0,
        "num_late_payments_30d": 0,
        "num_late_payments_90d": 0,
        "on_time_payment_rate": 0.99,
        "has_bankruptcy": 0,
        "savings_balance": 34000,
        "checking_balance": 11500,
    },
    "Borderline applicant": {
        "age": 33,
        "annual_income": 62000,
        "employment_years": 3.5,
        "home_ownership": "RENT",
        "loan_purpose": "DEBT_CONSOLIDATION",
        "loan_amount": 14500,
        "loan_term_months": 48,
        "interest_rate": 13.8,
        "total_existing_debt": 24000,
        "monthly_debt_payment": 950,
        "credit_limit": 18000,
        "credit_balance": 10200,
        "credit_history_years": 6.0,
        "num_open_accounts": 5,
        "num_credit_inquiries_6m": 2,
        "num_late_payments_30d": 1,
        "num_late_payments_90d": 0,
        "on_time_payment_rate": 0.92,
        "has_bankruptcy": 0,
        "savings_balance": 4200,
        "checking_balance": 2600,
    },
    "High-risk applicant": {
        "age": 27,
        "annual_income": 38000,
        "employment_years": 1.0,
        "home_ownership": "RENT",
        "loan_purpose": "SMALL_BUSINESS",
        "loan_amount": 15000,
        "loan_term_months": 60,
        "interest_rate": 21.5,
        "total_existing_debt": 31000,
        "monthly_debt_payment": 1380,
        "credit_limit": 10500,
        "credit_balance": 9800,
        "credit_history_years": 2.5,
        "num_open_accounts": 4,
        "num_credit_inquiries_6m": 5,
        "num_late_payments_30d": 4,
        "num_late_payments_90d": 2,
        "on_time_payment_rate": 0.68,
        "has_bankruptcy": 1,
        "savings_balance": 400,
        "checking_balance": 650,
    },
}

ENGINEERED_DOCS = [
    ("debt_to_income_ratio", "(monthly_debt_payment × 12) / annual_income", "Annualized existing debt burden relative to gross income"),
    ("total_debt_to_income", "(total_existing_debt + loan_amount) / annual_income", "Total leverage including requested loan"),
    ("loan_to_income_ratio", "loan_amount / annual_income", "Relative size of the new credit request"),
    ("credit_utilization", "credit_balance / credit_limit", "Share of revolving credit currently used (clipped 0–1.5)"),
    ("estimated_new_monthly_payment", "Amortized loan formula(loan, rate, term)", "Expected monthly installment for the requested loan"),
    ("post_loan_dti", "(monthly_debt + new_payment) / monthly_income", "Projected monthly debt-to-income after approval"),
    ("liquidity_ratio", "(savings + checking) / max(6 × monthly_debt, 500)", "Emergency liquid buffer covering 6 months of debt"),
    ("weighted_delinquency_score", "1.0×late_30d + 3.5×late_90d + 5.0×bankruptcy", "Severity-weighted history of missed payments"),
    ("payment_reliability_index", "on_time_payment_rate × ln(1 + credit_history_years)", "Rewards long, consistently clean repayment history"),
    ("credit_inquiry_intensity", "inquiries_6m / num_open_accounts", "Recent credit-seeking pressure relative to account base"),
    ("income_per_account", "annual_income / num_open_accounts", "Earnings capacity per active credit line"),
    ("employment_stability_ratio", "employment_years / max(age − 18, 1)", "Fraction of adult working life in current tenure"),
]


@st.cache_data(ttl="1h")
def load_metadata() -> dict[str, Any]:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl="1h")
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models(model_files: dict[str, str]) -> dict[str, Any]:
    return {name: joblib.load(MODELS_DIR / filename) for name, filename in model_files.items()}


def probability_to_score(prob: float) -> int:
    """Map predicted probability of creditworthiness linearly to a 300–850 illustrative scale."""
    return int(round(300 + np.clip(prob, 0.0, 1.0) * 550))


def score_band(score: int) -> tuple[str, str]:
    """Return label and semantic badge color for an illustrative credit score."""
    if score >= 740:
        return "Excellent", "green"
    if score >= 670:
        return "Good", "blue"
    if score >= 580:
        return "Fair", "orange"
    return "High risk", "red"


st.set_page_config(
    page_title="Credit scoring model",
    page_icon=":material/credit_score:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not METADATA_PATH.exists() or not DATA_PATH.exists():
    st.error("Model artifacts not found. Run `python src/train.py` to generate the dataset and train the models.")
    st.stop()

metadata = load_metadata()
df = load_dataset()
model_files = {name: info["file"] for name, info in metadata["models"].items()}
models = load_models(model_files)
model_names = list(metadata["models"].keys())
best_model_name = metadata["best_model"]

# Sidebar navigation and global controls
with st.sidebar:
    st.markdown("### :material/credit_score: Credit scoring")
    st.caption("Predict creditworthiness with classification models & engineered financial history features.")
    st.divider()

    view = st.radio(
        "Workspace view",
        options=[
            "Credit predictor",
            "Model evaluation",
            "Feature engineering & EDA",
            "Batch scoring",
        ],
        key="workspace_view",
    )

    st.divider()
    selected_model = st.selectbox(
        "Active classifier",
        options=model_names,
        index=model_names.index(best_model_name),
        key="active_model",
    )
    decision_threshold = st.slider(
        "Approval threshold",
        min_value=0.15,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Applicants with predicted creditworthy probability at or above this cutoff are approved.",
        key="decision_threshold",
    )

    st.divider()
    best_auc = metadata["models"][best_model_name]["metrics"]["roc_auc"]
    st.caption(
        f"Best model: **{best_model_name}**  \n"
        f"Test ROC-AUC: **{best_auc:.4f}**  \n"
        f"Dataset: **{metadata['dataset']['n_samples']:,}** records"
    )

# Page header
st.title("Credit scoring model")
st.caption(
    "Binary creditworthiness prediction using Logistic Regression, Decision Tree, and Random Forest "
    "trained on engineered financial history indicators."
)

# ---------------------------------------------------------------------------
# VIEW 1: LIVE CREDITWORTHINESS PREDICTOR
# ---------------------------------------------------------------------------
if view == "Credit predictor":
    st.subheader("Applicant creditworthiness assessment")

    preset_choice = st.segmented_control(
        "Load sample applicant profile",
        options=list(PRESET_PROFILES.keys()),
        default="Strong applicant",
        key="preset_profile",
    )
    defaults = PRESET_PROFILES[preset_choice or "Strong applicant"]

    with st.form("applicant_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**:material/person: Applicant & loan details**")
            age = st.number_input("Age (years)", min_value=18, max_value=80, value=int(defaults["age"]))
            annual_income = st.number_input("Annual income ($)", min_value=5000, max_value=1000000, value=int(defaults["annual_income"]), step=1000)
            employment_years = st.number_input("Employment length (years)", min_value=0.0, max_value=50.0, value=float(defaults["employment_years"]), step=0.5)
            home_ownership = st.selectbox("Home ownership", options=HOME_OWNERSHIP_LEVELS, index=HOME_OWNERSHIP_LEVELS.index(defaults["home_ownership"]))
            loan_purpose = st.selectbox("Loan purpose", options=LOAN_PURPOSES, index=LOAN_PURPOSES.index(defaults["loan_purpose"]))
            loan_amount = st.number_input("Requested loan amount ($)", min_value=500, max_value=200000, value=int(defaults["loan_amount"]), step=500)
            loan_term_months = st.selectbox("Loan term (months)", options=LOAN_TERMS, index=LOAN_TERMS.index(defaults["loan_term_months"]))

        with col2:
            st.markdown("**:material/account_balance: Debt & liquidity**")
            interest_rate = st.number_input("Interest rate (%)", min_value=1.0, max_value=36.0, value=float(defaults["interest_rate"]), step=0.1)
            total_existing_debt = st.number_input("Total existing debt ($)", min_value=0, max_value=1000000, value=int(defaults["total_existing_debt"]), step=500)
            monthly_debt_payment = st.number_input("Monthly debt payment ($)", min_value=0, max_value=50000, value=int(defaults["monthly_debt_payment"]), step=50)
            credit_limit = st.number_input("Total credit limit ($)", min_value=500, max_value=500000, value=int(defaults["credit_limit"]), step=500)
            credit_balance = st.number_input("Current credit balance ($)", min_value=0, max_value=500000, value=int(defaults["credit_balance"]), step=250)
            savings_balance = st.number_input("Savings balance ($)", min_value=0, max_value=1000000, value=int(defaults["savings_balance"]), step=500)
            checking_balance = st.number_input("Checking balance ($)", min_value=0, max_value=250000, value=int(defaults["checking_balance"]), step=250)

        with col3:
            st.markdown("**:material/history: Credit & payment history**")
            credit_history_years = st.number_input("Credit history length (years)", min_value=0.0, max_value=50.0, value=float(defaults["credit_history_years"]), step=0.5)
            num_open_accounts = st.number_input("Open credit accounts", min_value=1, max_value=40, value=int(defaults["num_open_accounts"]))
            num_credit_inquiries_6m = st.number_input("Hard inquiries (last 6 months)", min_value=0, max_value=20, value=int(defaults["num_credit_inquiries_6m"]))
            num_late_payments_30d = st.number_input("30-day late payments (24m)", min_value=0, max_value=20, value=int(defaults["num_late_payments_30d"]))
            num_late_payments_90d = st.number_input("90-day late payments (24m)", min_value=0, max_value=15, value=int(defaults["num_late_payments_90d"]))
            on_time_payment_rate = st.slider("On-time payment rate", min_value=0.30, max_value=1.00, value=float(defaults["on_time_payment_rate"]), step=0.01)
            has_bankruptcy = st.selectbox("Prior bankruptcy", options=[0, 1], index=int(defaults["has_bankruptcy"]), format_func=lambda v: "Yes" if v == 1 else "No")

        submitted = st.form_submit_button("Score applicant", type="primary", icon=":material/calculate:", width="content")

    # Always score current form values (works cleanly on load & after submit)
    input_row = pd.DataFrame(
        [
            {
                "age": age,
                "annual_income": annual_income,
                "employment_years": employment_years,
                "home_ownership": home_ownership,
                "loan_purpose": loan_purpose,
                "loan_amount": loan_amount,
                "loan_term_months": loan_term_months,
                "interest_rate": interest_rate,
                "total_existing_debt": total_existing_debt,
                "monthly_debt_payment": monthly_debt_payment,
                "credit_limit": credit_limit,
                "credit_balance": credit_balance,
                "credit_history_years": credit_history_years,
                "num_open_accounts": num_open_accounts,
                "num_credit_inquiries_6m": num_credit_inquiries_6m,
                "num_late_payments_30d": num_late_payments_30d,
                "num_late_payments_90d": num_late_payments_90d,
                "on_time_payment_rate": on_time_payment_rate,
                "has_bankruptcy": has_bankruptcy,
                "savings_balance": savings_balance,
                "checking_balance": checking_balance,
            }
        ]
    )

    engineered_row = engineer_features(input_row).iloc[0]
    predictions = {
        name: float(pipe.predict_proba(input_row)[0, 1]) for name, pipe in models.items()
    }
    active_prob = predictions[selected_model]
    active_score = probability_to_score(active_prob)
    band_label, band_color = score_band(active_score)
    approved = active_prob >= decision_threshold

    st.divider()
    with st.container(horizontal=True):
        st.metric(
            "Decision",
            "Approved" if approved else "High risk",
            f"Threshold {decision_threshold:.2f}",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Creditworthy probability",
            f"{active_prob:.1%}",
            f"Default risk {(1 - active_prob):.1%}",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Illustrative credit score",
            f"{active_score} / 850",
            band_label,
            delta_color="off",
            border=True,
        )
        st.metric(
            "Est. monthly payment",
            f"${engineered_row['estimated_new_monthly_payment']:,.0f}",
            f"Post-loan DTI {engineered_row['post_loan_dti']:.1%}",
            delta_color="off",
            border=True,
        )

    st.badge(
        f"{selected_model}: {'Creditworthy' if approved else 'High risk'} ({band_label} band)",
        color="green" if approved else "red",
        icon=":material/verified:" if approved else ":material/warning:",
    )

    c_left, c_right = st.columns([1.05, 1.2])
    with c_left:
        with st.container(border=True):
            st.subheader("Model consensus")
            comp_df = pd.DataFrame(
                [
                    {
                        "Model": name,
                        "Probability": prob,
                        "Decision": "Approved" if prob >= decision_threshold else "High risk",
                    }
                    for name, prob in predictions.items()
                ]
            )
            chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusEnd=4, height=34)
                .encode(
                    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Creditworthy probability")),
                    y=alt.Y("Model:N", sort=model_names, title=None),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(domain=list(MODEL_COLORS.keys()), range=list(MODEL_COLORS.values())),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Model:N"),
                        alt.Tooltip("Probability:Q", format=".1%"),
                        alt.Tooltip("Decision:N"),
                    ],
                )
            )
            rule = (
                alt.Chart(pd.DataFrame({"t": [decision_threshold]}))
                .mark_rule(color="#F87171", strokeDash=[5, 4], strokeWidth=2)
                .encode(x="t:Q")
            )
            st.altair_chart(
                (chart + rule).properties(height=180),
                width="stretch",
                alt="Predicted creditworthiness probability across all three models with decision threshold line",
            )
            st.caption(f"Dashed red line marks the active approval threshold ({decision_threshold:.2f}).")

    with c_right:
        with st.container(border=True):
            st.subheader("Key engineered financial ratios")
            ratio_rows = [
                ("Debt-to-income ratio", f"{engineered_row['debt_to_income_ratio']:.1%}", "Healthy < 36%", engineered_row["debt_to_income_ratio"] < 0.36),
                ("Post-loan DTI", f"{engineered_row['post_loan_dti']:.1%}", "Healthy < 43%", engineered_row["post_loan_dti"] < 0.43),
                ("Credit utilization", f"{engineered_row['credit_utilization']:.1%}", "Healthy < 30%", engineered_row["credit_utilization"] < 0.30),
                ("Total debt / income", f"{engineered_row['total_debt_to_income']:.2f}×", "Healthy < 0.80×", engineered_row["total_debt_to_income"] < 0.80),
                ("6-mo liquidity buffer", f"{engineered_row['liquidity_ratio']:.2f}×", "Healthy ≥ 1.00×", engineered_row["liquidity_ratio"] >= 1.00),
                ("Weighted delinquency", f"{engineered_row['weighted_delinquency_score']:.1f}", "Ideal = 0.0", engineered_row["weighted_delinquency_score"] == 0),
                ("Payment reliability index", f"{engineered_row['payment_reliability_index']:.2f}", "Higher is better", engineered_row["payment_reliability_index"] >= 1.8),
                ("Employment stability", f"{engineered_row['employment_stability_ratio']:.1%}", "Tenure / adult yrs", engineered_row["employment_stability_ratio"] >= 0.25),
            ]
            ratio_df = pd.DataFrame(
                [
                    {
                        "Engineered indicator": label,
                        "Value": val,
                        "Benchmark": bench,
                        "Signal": "Favorable" if ok else "Watch",
                    }
                    for label, val, bench, ok in ratio_rows
                ]
            )
            st.dataframe(
                ratio_df,
                hide_index=True,
                width="stretch",
                alt="Applicant engineered financial ratios compared to risk benchmarks",
            )


# ---------------------------------------------------------------------------
# VIEW 2: MODEL EVALUATION & METRICS
# ---------------------------------------------------------------------------
elif view == "Model evaluation":
    st.subheader(f"Evaluation metrics — {selected_model}")

    y_true = np.array(metadata["test_y_true"], dtype=int)
    y_prob = np.array(metadata["test_probabilities"][selected_model], dtype=float)
    y_pred = (y_prob >= decision_threshold).astype(int)
    m_base = metadata["models"][selected_model]["metrics"]

    cur_acc = accuracy_score(y_true, y_pred)
    cur_prec = precision_score(y_true, y_pred, zero_division=0)
    cur_rec = recall_score(y_true, y_pred, zero_division=0)
    cur_f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    with st.container(horizontal=True):
        st.metric("ROC-AUC (threshold-free)", f"{m_base['roc_auc']:.4f}", f"CV {m_base['cv_roc_auc_mean']:.4f} ± {m_base['cv_roc_auc_std']:.4f}", delta_color="off", border=True)
        st.metric("Precision", f"{cur_prec:.4f}", f"At {decision_threshold:.2f} cutoff", delta_color="off", border=True)
        st.metric("Recall", f"{cur_rec:.4f}", f"At {decision_threshold:.2f} cutoff", delta_color="off", border=True)
        st.metric("F1-score", f"{cur_f1:.4f}", f"CV (0.50) {m_base['cv_f1_mean']:.4f}", delta_color="off", border=True)
        st.metric("Accuracy", f"{cur_acc:.4f}", f"Approval rate {y_pred.mean():.1%}", delta_color="off", border=True)

    # Summary comparison table across all models (default 0.50 threshold)
    with st.container(border=True):
        st.subheader("All models comparison (test set @ 0.50 threshold)")
        summary_rows = []
        for name, info in metadata["models"].items():
            mt = info["metrics"]
            summary_rows.append(
                {
                    "Model": name,
                    "Accuracy": mt["accuracy"],
                    "Precision": mt["precision"],
                    "Recall": mt["recall"],
                    "F1-Score": mt["f1"],
                    "ROC-AUC": mt["roc_auc"],
                    "PR-AUC": mt["pr_auc"],
                    "5-Fold CV ROC-AUC": f"{mt['cv_roc_auc_mean']:.4f} ± {mt['cv_roc_auc_std']:.4f}",
                }
            )
        st.dataframe(
            pd.DataFrame(summary_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                "Precision": st.column_config.NumberColumn(format="%.4f"),
                "Recall": st.column_config.NumberColumn(format="%.4f"),
                "F1-Score": st.column_config.NumberColumn(format="%.4f"),
                "ROC-AUC": st.column_config.ProgressColumn(min_value=0.5, max_value=1.0, format="%.4f"),
                "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            },
            alt="Comparison table of classification metrics across Logistic Regression, Decision Tree, and Random Forest",
        )

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("ROC curves")
            roc_rows = []
            for name, info in metadata["models"].items():
                auc = info["metrics"]["roc_auc"]
                label = f"{name} (AUC={auc:.3f})"
                for x_val, y_val in zip(info["roc_curve"]["x"], info["roc_curve"]["y"]):
                    roc_rows.append({"FPR": x_val, "TPR": y_val, "Model": label})
            roc_df = pd.DataFrame(roc_rows)
            roc_chart = (
                alt.Chart(roc_df)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("FPR:Q", title="False positive rate", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("TPR:Q", title="True positive rate (Recall)", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                    tooltip=["Model:N", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
                )
            )
            diag = (
                alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
                .mark_line(strokeDash=[5, 4], color="#94A3B8")
                .encode(x="x:Q", y="y:Q")
            )
            st.altair_chart(
                (roc_chart + diag).properties(height=320),
                width="stretch",
                alt="ROC curves comparing Logistic Regression, Decision Tree, and Random Forest",
            )

    with col2:
        with st.container(border=True):
            st.subheader("Precision-recall curves")
            pr_rows = []
            for name, info in metadata["models"].items():
                ap = info["metrics"]["pr_auc"]
                label = f"{name} (AP={ap:.3f})"
                for prec_val, rec_val in zip(info["pr_curve"]["x"], info["pr_curve"]["y"]):
                    pr_rows.append({"Recall": rec_val, "Precision": prec_val, "Model": label})
            pr_df = pd.DataFrame(pr_rows)
            pr_chart = (
                alt.Chart(pr_df)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("Recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("Precision:Q", title="Precision", scale=alt.Scale(domain=[0.35, 1.0])),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                    tooltip=["Model:N", alt.Tooltip("Recall:Q", format=".3f"), alt.Tooltip("Precision:Q", format=".3f")],
                )
            )
            st.altair_chart(
                pr_chart.properties(height=320),
                width="stretch",
                alt="Precision-recall curves for the three credit scoring classifiers",
            )

    col3, col4 = st.columns([1.0, 1.35])
    with col3:
        with st.container(border=True):
            st.subheader(f"Confusion matrix (@ {decision_threshold:.2f})")
            cm_df = pd.DataFrame(
                [
                    {"Actual": "High risk (0)", "Predicted": "High risk (0)", "Count": int(cm[0, 0])},
                    {"Actual": "High risk (0)", "Predicted": "Good (1)", "Count": int(cm[0, 1])},
                    {"Actual": "Good (1)", "Predicted": "High risk (0)", "Count": int(cm[1, 0])},
                    {"Actual": "Good (1)", "Predicted": "Good (1)", "Count": int(cm[1, 1])},
                ]
            )
            heat = (
                alt.Chart(cm_df)
                .mark_rect(cornerRadius=4)
                .encode(
                    x=alt.X("Predicted:N", title="Predicted class"),
                    y=alt.Y("Actual:N", title="Actual class"),
                    color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                    tooltip=["Actual:N", "Predicted:N", "Count:Q"],
                )
            )
            text = (
                alt.Chart(cm_df)
                .mark_text(fontSize=20, fontWeight="bold", color="#F8FAFC")
                .encode(x="Predicted:N", y="Actual:N", text="Count:Q")
            )
            st.altair_chart(
                (heat + text).properties(height=280),
                width="stretch",
                alt="Interactive confusion matrix at the chosen probability threshold",
            )
            st.caption(f"False positives (bad loans approved): **{int(cm[0, 1])}** · False negatives (good loans rejected): **{int(cm[1, 0])}**")

    with col4:
        with st.container(border=True):
            st.subheader(f"Top predictive features — {selected_model}")
            imp_df = pd.DataFrame(metadata["models"][selected_model]["feature_importance"][:12])
            if selected_model == "Logistic Regression":
                imp_chart = (
                    alt.Chart(imp_df)
                    .mark_bar(cornerRadiusEnd=3)
                    .encode(
                        x=alt.X("coefficient:Q", title="Standardized coefficient (+ favors creditworthy)"),
                        y=alt.Y("feature:N", sort=alt.EncodingSortField(field="importance", order="descending"), title=None),
                        color=alt.condition(
                            alt.datum.coefficient >= 0,
                            alt.value("#34D399"),
                            alt.value("#F87171"),
                        ),
                        tooltip=["feature:N", alt.Tooltip("coefficient:Q", format=".4f")],
                    )
                )
            else:
                imp_chart = (
                    alt.Chart(imp_df)
                    .mark_bar(cornerRadiusEnd=3, color=MODEL_COLORS[selected_model])
                    .encode(
                        x=alt.X("importance:Q", title="Feature importance"),
                        y=alt.Y("feature:N", sort="-x", title=None),
                        tooltip=["feature:N", alt.Tooltip("importance:Q", format=".4f")],
                    )
                )
            st.altair_chart(
                imp_chart.properties(height=300),
                width="stretch",
                alt="Top 12 predictive financial features for the active classification model",
            )

    with st.container(border=True):
        st.subheader(f"Threshold trade-off curve — {selected_model}")
        thr_df = pd.DataFrame(metadata["models"][selected_model]["threshold_table"])
        thr_long = thr_df.melt(
            id_vars=["threshold"],
            value_vars=["precision", "recall", "f1", "accuracy"],
            var_name="Metric",
            value_name="Score",
        )
        thr_chart = (
            alt.Chart(thr_long)
            .mark_line(point=True, strokeWidth=2)
            .encode(
                x=alt.X("threshold:Q", title="Approval probability threshold"),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.35, 1.0])),
                color="Metric:N",
                tooltip=["Metric:N", alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("Score:Q", format=".4f")],
            )
        )
        sel_rule = (
            alt.Chart(pd.DataFrame({"threshold": [decision_threshold]}))
            .mark_rule(color="#F8FAFC", strokeDash=[4, 4])
            .encode(x="threshold:Q")
        )
        st.altair_chart(
            (thr_chart + sel_rule).properties(height=270),
            width="stretch",
            alt="Precision, recall, F1, and accuracy plotted across probability thresholds",
        )


# ---------------------------------------------------------------------------
# VIEW 3: FEATURE ENGINEERING & EDA
# ---------------------------------------------------------------------------
elif view == "Feature engineering & EDA":
    st.subheader("Financial history dataset & feature engineering")

    with st.container(horizontal=True):
        st.metric("Total applicants", f"{len(df):,}", border=True)
        st.metric("Creditworthy rate", f"{df[TARGET_COLUMN].mean():.1%}", f"{int(df[TARGET_COLUMN].sum()):,} good / {int((df[TARGET_COLUMN] == 0).sum()):,} high risk", delta_color="off", border=True)
        st.metric("Raw features", str(len(RAW_NUMERIC_FEATURES) + len(RAW_CATEGORICAL_FEATURES)), f"{len(RAW_NUMERIC_FEATURES)} numeric · {len(RAW_CATEGORICAL_FEATURES)} categorical", delta_color="off", border=True)
        st.metric("Engineered features", str(len(ENGINEERED_FEATURES)), "Computed inside sklearn Pipeline", delta_color="off", border=True)

    with st.container(border=True):
        st.subheader("Engineered feature catalog")
        doc_df = pd.DataFrame(ENGINEERED_DOCS, columns=["Feature name", "Formula", "Financial rationale"])
        st.dataframe(
            doc_df,
            hide_index=True,
            width="stretch",
            alt="Catalog of engineered financial features, formulas, and risk rationale",
        )

    enriched = engineer_features(df.copy())
    enriched["Outcome"] = enriched[TARGET_COLUMN].map({0: "High risk (0)", 1: "Creditworthy (1)"})

    with st.container(border=True):
        st.subheader("Explore feature distributions by creditworthiness")
        feat_choice = st.selectbox(
            "Select feature to inspect",
            options=ENGINEERED_FEATURES + RAW_NUMERIC_FEATURES,
            index=0,
            key="eda_feature",
        )
        plot_df = enriched[[feat_choice, "Outcome"]].dropna().copy()
        # Trim extreme 1% tail for clearer histogram display
        hi = float(plot_df[feat_choice].quantile(0.99))
        plot_df = plot_df[plot_df[feat_choice] <= hi]

        hist = (
            alt.Chart(plot_df)
            .mark_bar(opacity=0.65)
            .encode(
                x=alt.X(f"{feat_choice}:Q", bin=alt.Bin(maxbins=32), title=feat_choice),
                y=alt.Y("count():Q", stack=None, title="Applicants"),
                color=alt.Color(
                    "Outcome:N",
                    scale=alt.Scale(domain=["Creditworthy (1)", "High risk (0)"], range=["#34D399", "#F87171"]),
                ),
                tooltip=["Outcome:N", alt.Tooltip("count():Q", title="Applicants")],
            )
        )
        st.altair_chart(
            hist.properties(height=320),
            width="stretch",
            alt=f"Histogram of {feat_choice} split by creditworthiness outcome",
        )

    if metadata["dataset"]["missing_counts"]:
        miss_df = pd.DataFrame(
            [
                {"Column": col, "Missing values": cnt, "Strategy": "Median imputation inside Pipeline"}
                for col, cnt in metadata["dataset"]["missing_counts"].items()
            ]
        )
        with st.container(border=True):
            st.subheader("Missing values handled by preprocessing")
            st.dataframe(miss_df, hide_index=True, width="stretch", alt="Missing values handled by pipeline imputation")

    with st.expander("Preview raw dataset (first 50 rows)"):
        st.dataframe(df.head(50), hide_index=True, width="stretch", alt="First 50 rows of the credit scoring dataset")


# ---------------------------------------------------------------------------
# VIEW 4: BATCH SCORING
# ---------------------------------------------------------------------------
else:
    st.subheader("Batch applicant scoring")
    st.caption(
        "Upload a CSV containing raw financial columns to score multiple applicants at once "
        f"using **{selected_model}** at threshold **{decision_threshold:.2f}**."
    )

    required_cols = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES
    sample_template = df[required_cols].head(25)

    st.download_button(
        label="Download sample CSV (25 applicants)",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_credit_applicants.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    uploaded = st.file_uploader("Upload applicant CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing_cols = [c for c in required_cols if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Uploaded file is missing required columns: {', '.join(missing_cols)}")
        else:
            pipe = models[selected_model]
            probs = pipe.predict_proba(batch_df[required_cols])[:, 1]
            scored = batch_df.copy()
            scored["creditworthy_probability"] = np.round(probs, 4)
            scored["illustrative_score"] = [probability_to_score(p) for p in probs]
            scored["decision"] = np.where(probs >= decision_threshold, "Approved", "High risk")
            scored["risk_band"] = [score_band(s)[0] for s in scored["illustrative_score"]]

            with st.container(horizontal=True):
                st.metric("Applicants scored", f"{len(scored):,}", border=True)
                st.metric("Approved", f"{int((scored['decision'] == 'Approved').sum()):,}", f"{(scored['decision'] == 'Approved').mean():.1%}", delta_color="off", border=True)
                st.metric("High risk", f"{int((scored['decision'] == 'High risk').sum()):,}", f"{(scored['decision'] == 'High risk').mean():.1%}", delta_color="off", border=True)
                st.metric("Average score", f"{scored['illustrative_score'].mean():.0f} / 850", border=True)

            st.dataframe(
                scored[["creditworthy_probability", "illustrative_score", "risk_band", "decision"] + required_cols[:6]],
                hide_index=True,
                width="stretch",
                alt="Batch creditworthiness scoring results",
            )
            st.download_button(
                label="Download scored results CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_credit_applicants.csv",
                mime="text/csv",
                type="primary",
                icon=":material/download:",
            )
