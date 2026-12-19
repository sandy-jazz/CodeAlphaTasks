"""Generate a realistic synthetic dataset for creditworthiness classification.

The dataset simulates past financial history for 5,000 loan applicants with
correlated financial variables, realistic noise, class imbalance (~70/30), and
a small fraction of missing values to exercise preprocessing pipelines.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


HOME_OWNERSHIP_LEVELS = ["RENT", "MORTGAGE", "OWN"]
LOAN_PURPOSES = [
    "DEBT_CONSOLIDATION",
    "CREDIT_CARD",
    "HOME_IMPROVEMENT",
    "AUTO",
    "EDUCATION",
    "MEDICAL",
    "SMALL_BUSINESS",
]
LOAN_TERMS = [12, 24, 36, 48, 60]


def generate_credit_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible synthetic credit history dataset."""
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(loc=39, scale=11, size=n_samples).round(), 21, 70).astype(int)

    # Income correlates modestly with age and employment stability
    max_emp = np.maximum(age - 20, 1)
    employment_years = np.clip(
        rng.gamma(shape=2.2, scale=3.2, size=n_samples),
        0,
        max_emp,
    ).round(1)

    log_income = rng.normal(loc=10.85, scale=0.52, size=n_samples) + 0.012 * employment_years
    annual_income = np.clip(np.exp(log_income), 18_000, 320_000).round(-2)

    home_ownership = rng.choice(HOME_OWNERSHIP_LEVELS, size=n_samples, p=[0.42, 0.43, 0.15])
    loan_purpose = rng.choice(
        LOAN_PURPOSES,
        size=n_samples,
        p=[0.30, 0.22, 0.14, 0.12, 0.08, 0.07, 0.07],
    )
    loan_term_months = rng.choice(LOAN_TERMS, size=n_samples, p=[0.08, 0.16, 0.40, 0.14, 0.22])

    # Latent financial health factor introduces realistic correlations
    latent_health = rng.normal(0.0, 1.0, size=n_samples)

    credit_history_years = np.clip(
        (age - 19) * rng.uniform(0.35, 0.90, size=n_samples) + rng.normal(0, 1.5, size=n_samples),
        0.5,
        40.0,
    ).round(1)

    num_open_accounts = np.clip(
        rng.poisson(lam=5.2, size=n_samples) + 1,
        1,
        20,
    ).astype(int)

    # Credit limit grows with income and credit history
    credit_limit = np.clip(
        annual_income * rng.uniform(0.18, 0.65, size=n_samples)
        * (1.0 + 0.025 * credit_history_years),
        2_000,
        150_000,
    ).round(-2)

    # Utilization inversely correlated with latent health
    base_util = 1.0 / (1.0 + np.exp(0.95 * latent_health + 0.25))
    utilization = np.clip(base_util + rng.normal(0, 0.16, size=n_samples), 0.01, 1.25)
    credit_balance = (credit_limit * utilization).round(0)

    # Existing debt includes revolving + installment debt
    total_existing_debt = np.clip(
        credit_balance + annual_income * np.clip(rng.gamma(1.6, 0.14, size=n_samples) - 0.06 * latent_health, 0.02, 1.4),
        0,
        400_000,
    ).round(-1)

    monthly_debt_payment = np.clip(
        total_existing_debt * rng.uniform(0.022, 0.048, size=n_samples)
        + credit_balance * 0.02,
        0,
        15_000,
    ).round(2)

    # Loan request relative to income
    loan_amount = np.clip(
        annual_income * rng.uniform(0.08, 0.45, size=n_samples),
        1_500,
        65_000,
    ).round(-2)

    # Delinquencies and payment history correlated with latent health
    late_30_rate = np.exp(-0.9 - 0.85 * latent_health)
    num_late_payments_30d = np.clip(rng.poisson(lam=late_30_rate), 0, 12).astype(int)

    late_90_rate = np.exp(-2.2 - 1.15 * latent_health)
    num_late_payments_90d = np.clip(rng.poisson(lam=late_90_rate), 0, 8).astype(int)

    inquiries_rate = np.exp(0.05 - 0.45 * latent_health)
    num_credit_inquiries_6m = np.clip(rng.poisson(lam=inquiries_rate), 0, 8).astype(int)

    bankruptcy_prob = 1.0 / (1.0 + np.exp(3.2 + 1.1 * latent_health))
    has_bankruptcy = rng.binomial(1, bankruptcy_prob).astype(int)

    on_time_payment_rate = np.clip(
        0.99
        - 0.045 * num_late_payments_30d
        - 0.11 * num_late_payments_90d
        - 0.08 * has_bankruptcy
        + rng.normal(0, 0.025, size=n_samples),
        0.35,
        1.00,
    ).round(3)

    # Liquid balances
    savings_balance = np.clip(
        annual_income * np.exp(-2.3 + 0.75 * latent_health + rng.normal(0, 0.7, size=n_samples)),
        0,
        250_000,
    ).round(0)
    checking_balance = np.clip(
        (annual_income / 12.0) * np.exp(-0.2 + 0.35 * latent_health + rng.normal(0, 0.55, size=n_samples)),
        50,
        60_000,
    ).round(0)

    # Interest rate reflects risk profile + loan term
    interest_rate = np.clip(
        11.2
        - 2.6 * latent_health
        + 4.5 * utilization
        + 0.045 * (loan_term_months - 36)
        + 1.6 * num_late_payments_90d
        + rng.normal(0, 1.8, size=n_samples),
        4.5,
        28.9,
    ).round(2)

    # Compute target probability using realistic credit risk log-odds
    dti = (monthly_debt_payment * 12.0) / np.maximum(annual_income, 1.0)
    lti = loan_amount / np.maximum(annual_income, 1.0)
    liquidity = (savings_balance + checking_balance) / np.maximum(monthly_debt_payment * 6.0, 500.0)

    purpose_effect = pd.Series(loan_purpose).map(
        {
            "HOME_IMPROVEMENT": 0.25,
            "AUTO": 0.20,
            "EDUCATION": 0.10,
            "DEBT_CONSOLIDATION": -0.05,
            "CREDIT_CARD": -0.10,
            "MEDICAL": -0.20,
            "SMALL_BUSINESS": -0.45,
        }
    ).to_numpy()
    home_effect = pd.Series(home_ownership).map(
        {"OWN": 0.35, "MORTGAGE": 0.25, "RENT": -0.15}
    ).to_numpy()

    # Nonlinear penalty for stacked risk factors so tree ensembles can shine slightly
    stacked_risk_penalty = (
        -0.95 * ((utilization > 0.75) & (num_late_payments_30d >= 2)).astype(float)
        -0.80 * ((dti > 0.42) & (liquidity < 0.8)).astype(float)
        +0.45 * ((on_time_payment_rate >= 0.96) & (credit_history_years >= 8)).astype(float)
    )

    log_odds = (
        1.55
        - 2.65 * dti
        - 1.45 * lti
        - 2.05 * utilization
        + 3.10 * (on_time_payment_rate - 0.88)
        - 0.42 * num_late_payments_30d
        - 0.95 * num_late_payments_90d
        - 0.28 * num_credit_inquiries_6m
        - 1.35 * has_bankruptcy
        + 0.055 * np.minimum(credit_history_years, 20)
        + 0.045 * np.minimum(employment_years, 15)
        + 0.28 * np.log1p(np.minimum(liquidity, 10))
        - 0.055 * (interest_rate - 11.0)
        + purpose_effect
        + home_effect
        + stacked_risk_penalty
        + rng.normal(0, 0.85, size=n_samples)  # unobservable real-world factors
    )

    prob_good = 1.0 / (1.0 + np.exp(-log_odds))
    creditworthy = rng.binomial(1, prob_good).astype(int)

    df = pd.DataFrame(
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
            "creditworthy": creditworthy,
        }
    )

    # Inject small realistic missingness (~2–3%) in selected financial history columns
    for col, frac in [
        ("employment_years", 0.03),
        ("savings_balance", 0.025),
        ("credit_limit", 0.02),
    ]:
        missing_idx = rng.choice(n_samples, size=int(n_samples * frac), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


def save_dataset(output_path: Path, n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate and persist the credit dataset as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_credit_dataset(n_samples=n_samples, seed=seed)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    out = project_root / "data" / "credit_data.csv"
    data = save_dataset(out)
    pos_rate = data["creditworthy"].mean()
    print(f"Saved {len(data):,} records to {out} (creditworthy rate: {pos_rate:.1%})")
