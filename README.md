# Credit Scoring Model

Predict an individual's **creditworthiness** (`1 = Creditworthy`, `0 = High Risk`) from historical financial data using scikit-learn classification pipelines, domain-specific feature engineering, comprehensive evaluation metrics, and an interactive Streamlit dashboard.

## Results (Held-Out Test Set, n = 1,000)

Trained on **4,000** applicants (54.9% creditworthy, 45.1% high risk) with stratified 80/20 split and 5-fold stratified cross-validation at the default `0.50` decision threshold:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** *(best ROC-AUC)* | 0.7830 | **0.7852** | 0.8324 | 0.8081 | **0.8623** | **0.8634** | 0.8543 ± 0.0126 |
| **Random Forest** | 0.7830 | 0.7804 | **0.8415** | **0.8098** | 0.8599 | 0.8628 | 0.8460 ± 0.0122 |
| **Decision Tree** | 0.7680 | 0.7786 | 0.8069 | 0.7925 | 0.8271 | 0.8114 | 0.8109 ± 0.0143 |

> The dataset in `data/credit_data.csv` is synthetically generated with realistic financial correlations, nonlinear risk penalties, unobservable noise, and ~2–3% missing values in selected columns (`employment_years`, `savings_balance`, `credit_limit`) to exercise end-to-end preprocessing pipelines with zero data leakage.

## Project Structure

```text
Credit Scoring Model/
├── .streamlit/config.toml         # Dark financial dashboard theme
├── data/credit_data.csv           # 5,000-row financial history dataset
├── models/
│   ├── logistic_regression.joblib # Fitted sklearn Pipeline
│   ├── decision_tree.joblib       # Fitted sklearn Pipeline
│   ├── random_forest.joblib       # Fitted sklearn Pipeline
│   ├── best_model.joblib          # Top classifier by ROC-AUC
│   └── metadata.json              # Metrics, CV scores, curves, importances
├── reports/
│   ├── model_comparison.png
│   ├── roc_curves.png
│   ├── precision_recall_curves.png
│   ├── confusion_matrices.png
│   ├── feature_importance.png
│   └── eda_overview.png
├── src/
│   ├── generate_dataset.py        # Reproducible synthetic dataset generator
│   ├── features.py                # Shared sklearn FinancialFeatureEngineer transformer
│   └── train.py                   # Split, 5-fold CV, training, evaluation & chart export
├── tests/test_pipeline.py         # Automated feature, model & Streamlit AppTest checks
├── app.py                         # Interactive Streamlit dashboard
└── requirements.txt
```

## Engineered Financial Features

Implemented inside `src/features.py` (`FinancialFeatureEngineer`) as part of every model's scikit-learn `Pipeline`:

- `debt_to_income_ratio` — annualized monthly debt payment divided by annual income
- `total_debt_to_income` — existing debt plus requested loan divided by annual income
- `loan_to_income_ratio` — requested loan amount divided by annual income
- `credit_utilization` — revolving balance divided by credit limit
- `estimated_new_monthly_payment` — amortized installment for the requested loan
- `post_loan_dti` — projected monthly DTI including the new loan payment
- `liquidity_ratio` — liquid cash relative to 6 months of existing debt payments
- `weighted_delinquency_score` — `1.0 × late_30d + 3.5 × late_90d + 5.0 × bankruptcy`
- `payment_reliability_index` — `on_time_payment_rate × ln(1 + credit_history_years)`
- `credit_inquiry_intensity` — recent hard inquiries per open account
- `income_per_account` — annual income divided by open accounts
- `employment_stability_ratio` — employment years divided by adult working years

## Quick Start

```powershell
# 1. Create and activate a virtual environment (optional if packages are installed)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. (Optional) Regenerate data, retrain models, and rebuild evaluation plots
python src/train.py

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py

# 4. Run automated checks
python tests/test_pipeline.py
```

## Dashboard Views

- **Credit predictor** — score sample or custom applicants, compare all three models against an adjustable approval threshold, inspect the illustrative 300–850 score band, and review engineered ratios vs. benchmarks.
- **Model evaluation** — inspect Precision, Recall, F1-Score, Accuracy, ROC-AUC, PR-AUC, interactive ROC/PR curves, threshold-adjusted confusion matrix, feature importances, and threshold trade-off curves.
- **Feature engineering & EDA** — browse the engineered feature catalog, compare feature distributions by outcome, and inspect missing-value imputation stats.
- **Batch scoring** — download a sample CSV template, upload applicant files, and export predictions with probabilities and risk bands.
