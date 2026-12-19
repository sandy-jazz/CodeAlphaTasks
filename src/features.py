"""Feature engineering module for creditworthiness modeling.

Defines a scikit-learn compatible transformer so raw financial inputs are
transformed identically during cross-validation, evaluation, and live inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


RAW_NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "total_existing_debt",
    "monthly_debt_payment",
    "credit_limit",
    "credit_balance",
    "credit_history_years",
    "num_open_accounts",
    "num_credit_inquiries_6m",
    "num_late_payments_30d",
    "num_late_payments_90d",
    "on_time_payment_rate",
    "has_bankruptcy",
    "savings_balance",
    "checking_balance",
]

RAW_CATEGORICAL_FEATURES = [
    "home_ownership",
    "loan_purpose",
]

ENGINEERED_FEATURES = [
    "debt_to_income_ratio",
    "total_debt_to_income",
    "loan_to_income_ratio",
    "credit_utilization",
    "estimated_new_monthly_payment",
    "post_loan_dti",
    "liquidity_ratio",
    "weighted_delinquency_score",
    "payment_reliability_index",
    "credit_inquiry_intensity",
    "income_per_account",
    "employment_stability_ratio",
]

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
TARGET_COLUMN = "creditworthy"


def compute_monthly_payment(
    loan_amount: pd.Series,
    annual_rate_pct: pd.Series,
    term_months: pd.Series,
) -> pd.Series:
    """Standard fixed-rate amortized monthly payment calculation."""
    monthly_rate = (annual_rate_pct / 100.0) / 12.0
    n = np.maximum(term_months.astype(float), 1.0)
    # Handle zero-rate loans gracefully
    factor = np.where(
        monthly_rate > 1e-9,
        (monthly_rate * np.power(1.0 + monthly_rate, n)) / np.maximum(np.power(1.0 + monthly_rate, n) - 1.0, 1e-9),
        1.0 / n,
    )
    return loan_amount.astype(float) * factor


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-specific financial ratios and risk indicators to a copy of df."""
    out = df.copy()

    safe_income = out["annual_income"].astype(float).clip(lower=1.0)
    safe_monthly_income = safe_income / 12.0
    safe_limit = out["credit_limit"].astype(float).clip(lower=1.0)
    safe_accounts = out["num_open_accounts"].astype(float).clip(lower=1.0)
    safe_adult_years = (out["age"].astype(float) - 18.0).clip(lower=1.0)

    out["debt_to_income_ratio"] = (out["monthly_debt_payment"].astype(float) * 12.0) / safe_income
    out["total_debt_to_income"] = (
        out["total_existing_debt"].astype(float) + out["loan_amount"].astype(float)
    ) / safe_income
    out["loan_to_income_ratio"] = out["loan_amount"].astype(float) / safe_income
    out["credit_utilization"] = (out["credit_balance"].astype(float) / safe_limit).clip(lower=0.0, upper=1.5)

    est_payment = compute_monthly_payment(
        out["loan_amount"],
        out["interest_rate"],
        out["loan_term_months"],
    )
    out["estimated_new_monthly_payment"] = est_payment
    out["post_loan_dti"] = (out["monthly_debt_payment"].astype(float) + est_payment) / safe_monthly_income

    liquid_assets = out["savings_balance"].astype(float) + out["checking_balance"].astype(float)
    six_month_debt = (out["monthly_debt_payment"].astype(float) * 6.0).clip(lower=500.0)
    out["liquidity_ratio"] = (liquid_assets / six_month_debt).clip(lower=0.0, upper=25.0)

    out["weighted_delinquency_score"] = (
        out["num_late_payments_30d"].astype(float) * 1.0
        + out["num_late_payments_90d"].astype(float) * 3.5
        + out["has_bankruptcy"].astype(float) * 5.0
    )
    out["payment_reliability_index"] = out["on_time_payment_rate"].astype(float) * np.log1p(
        out["credit_history_years"].astype(float).clip(lower=0.0)
    )
    out["credit_inquiry_intensity"] = out["num_credit_inquiries_6m"].astype(float) / safe_accounts
    out["income_per_account"] = safe_income / safe_accounts
    out["employment_stability_ratio"] = (
        out["employment_years"].astype(float) / safe_adult_years
    ).clip(lower=0.0, upper=1.0)

    return out


class FinancialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless sklearn transformer that appends engineered financial features."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FinancialFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_features(pd.DataFrame(X))
