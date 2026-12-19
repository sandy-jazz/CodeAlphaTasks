"""Train, cross-validate, evaluate, and persist creditworthiness classifiers.

Trains three classification pipelines on engineered financial history features:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest

Saves fitted pipelines, JSON metadata (metrics, curves, feature importances),
and static evaluation charts under ``reports/``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (  # noqa: E402
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET_COLUMN,
    FinancialFeatureEngineer,
    engineer_features,
)
from src.generate_dataset import save_dataset  # noqa: E402


DATA_PATH = PROJECT_ROOT / "data" / "credit_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_FILE_MAP = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}

PALETTE = {
    "bg": "#0F172A",
    "card": "#1E293B",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "grid": "#334155",
    "Logistic Regression": "#60A5FA",
    "Decision Tree": "#FBBF24",
    "Random Forest": "#34D399",
    "bad": "#F87171",
    "good": "#34D399",
}


def configure_plot_style() -> None:
    """Apply a consistent dark slate visual style matching the Streamlit theme."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["card"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.labelcolor": PALETTE["text"],
            "text.color": PALETTE["text"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": PALETTE["grid"],
            "grid.alpha": 0.45,
            "legend.facecolor": PALETTE["card"],
            "legend.edgecolor": PALETTE["grid"],
            "font.size": 10,
            "savefig.facecolor": PALETTE["bg"],
            "savefig.dpi": 160,
        }
    )


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build imputation, optional scaling, and encoding transformer."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, RAW_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipelines() -> dict[str, Pipeline]:
    """Construct full end-to-end classification pipelines."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("features", FinancialFeatureEngineer()),
                ("preprocess", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(C=0.5, max_iter=1000, random_state=42),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("features", FinancialFeatureEngineer()),
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_leaf=30,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("features", FinancialFeatureEngineer()),
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=8,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def extract_feature_names(pipeline: Pipeline) -> list[str]:
    """Return human-readable feature names after ColumnTransformer."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
    names = preprocessor.get_feature_names_out()
    return [n.replace("num__", "").replace("cat__", "") for n in names]


def extract_feature_importance(pipeline: Pipeline, model_name: str) -> list[dict[str, float | str]]:
    """Extract normalized importance scores (or signed coefficients for logistic)."""
    feature_names = extract_feature_names(pipeline)
    clf = pipeline.named_steps["classifier"]

    if hasattr(clf, "feature_importances_"):
        raw = clf.feature_importances_
        items = [
            {"feature": f, "importance": float(v), "direction": "nonlinear"}
            for f, v in zip(feature_names, raw)
        ]
        items.sort(key=lambda d: d["importance"], reverse=True)
        return items[:20]

    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        total_abs = float(np.sum(np.abs(coefs))) or 1.0
        items = [
            {
                "feature": f,
                "importance": float(abs(c) / total_abs),
                "coefficient": float(c),
                "direction": "positive" if c >= 0 else "negative",
            }
            for f, c in zip(feature_names, coefs)
        ]
        items.sort(key=lambda d: d["importance"], reverse=True)
        return items[:20]

    return []


def downsample_curve(x: np.ndarray, y: np.ndarray, thresholds: np.ndarray | None = None, max_points: int = 120) -> dict[str, list[float]]:
    """Downsample curve arrays evenly so metadata.json stays compact and crisp."""
    n = len(x)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    result: dict[str, list[float]] = {
        "x": [round(float(v), 5) for v in x[idx]],
        "y": [round(float(v), 5) for v in y[idx]],
    }
    if thresholds is not None:
        # Handle precision_recall_curve returning len(thresholds) == len(x) - 1
        t_aligned = np.append(thresholds, thresholds[-1]) if len(thresholds) == n - 1 else thresholds
        result["thresholds"] = [round(float(v), 5) for v in np.clip(t_aligned[idx], 0.0, 1.0)]
    return result


def compute_threshold_table(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict[str, float]]:
    """Precompute classification metrics across probability decision thresholds."""
    rows: list[dict[str, float]] = []
    for thr in np.round(np.arange(0.15, 0.90, 0.05), 2):
        preds = (y_prob >= thr).astype(int)
        rows.append(
            {
                "threshold": float(thr),
                "accuracy": round(float(accuracy_score(y_true, preds)), 4),
                "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
                "approval_rate": round(float(preds.mean()), 4),
            }
        )
    return rows


def save_plots(
    df: pd.DataFrame,
    results: dict[str, dict[str, Any]],
    best_model_name: str,
) -> None:
    """Generate and save evaluation and EDA plots into reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    # 1. Model Comparison Bar Chart
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    model_names = list(results.keys())
    x = np.arange(len(metric_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, name in enumerate(model_names):
        vals = [results[name]["metrics"][k] for k in metric_keys]
        bars = ax.bar(x + (i - 1) * width, vals, width=width, label=name, color=PALETTE[name], alpha=0.92)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["text"])
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Held-Out Test Set)", fontweight="bold", pad=28)
    ax.grid(axis="y", linestyle="--")
    ax.legend(frameon=True, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_comparison.png")
    plt.close(fig)

    # 2. Combined ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["muted"], linewidth=1.2, label="Random Baseline (AUC = 0.500)")
    for name, res in results.items():
        ax.plot(
            res["roc_curve"]["x"],
            res["roc_curve"]["y"],
            color=PALETTE[name],
            linewidth=2.3,
            label=f"{name} (AUC = {res['metrics']['roc_auc']:.3f})",
        )
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Creditworthiness Classification", fontweight="bold", pad=12)
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_curves.png")
    plt.close(fig)

    # 3. Combined Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    baseline = float(df[TARGET_COLUMN].mean())
    ax.axhline(baseline, linestyle="--", color=PALETTE["muted"], linewidth=1.2, label=f"No-Skill Baseline (AP = {baseline:.3f})")
    for name, res in results.items():
        ax.plot(
            res["pr_curve"]["y"],  # recall
            res["pr_curve"]["x"],  # precision
            color=PALETTE[name],
            linewidth=2.3,
            label=f"{name} (AP = {res['metrics']['pr_auc']:.3f})",
        )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves", fontweight="bold", pad=12)
    ax.set_ylim(0.35, 1.02)
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "precision_recall_curves.png")
    plt.close(fig)

    # 4. Side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    for ax, (name, res) in zip(axes, results.items()):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["High Risk (0)", "Good (1)"],
            yticklabels=["High Risk (0)", "Good (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{name}\nF1 = {res['metrics']['f1']:.3f}", fontweight="bold", fontsize=11)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices (Threshold = 0.50)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Feature Importance (Random Forest vs Logistic Regression)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8))
    rf_imp = pd.DataFrame(results["Random Forest"]["feature_importance"][:12]).iloc[::-1]
    axes[0].barh(rf_imp["feature"], rf_imp["importance"], color=PALETTE["Random Forest"], alpha=0.92)
    axes[0].set_title("Top 12 Features — Random Forest", fontweight="bold")
    axes[0].set_xlabel("Gini Feature Importance")
    axes[0].grid(axis="x", linestyle="--")

    lr_imp = pd.DataFrame(results["Logistic Regression"]["feature_importance"][:12]).iloc[::-1]
    bar_colors = [PALETTE["good"] if d == "positive" else PALETTE["bad"] for d in lr_imp["direction"]]
    axes[1].barh(lr_imp["feature"], lr_imp["coefficient"], color=bar_colors, alpha=0.92)
    axes[1].axvline(0, color=PALETTE["muted"], linewidth=1)
    axes[1].set_title("Top 12 Coefficients — Logistic Regression", fontweight="bold")
    axes[1].set_xlabel("Standardized Coefficient (Green = Creditworthy)")
    axes[1].grid(axis="x", linestyle="--")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png")
    plt.close(fig)

    # 6. EDA Overview (Engineered Ratios vs Creditworthiness)
    enriched = engineer_features(df.copy())
    enriched["Status"] = enriched[TARGET_COLUMN].map({0: "High Risk", 1: "Creditworthy"})

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    # Target counts
    counts = enriched["Status"].value_counts()
    axes[0, 0].bar(counts.index, counts.values, color=[PALETTE["good"], PALETTE["bad"]], alpha=0.9)
    for idx, val in enumerate(counts.values):
        axes[0, 0].text(idx, val + 60, f"{val:,} ({val/len(enriched):.1%})", ha="center", fontweight="bold")
    axes[0, 0].set_ylim(0, counts.max() * 1.16)
    axes[0, 0].set_title("Class Distribution", fontweight="bold")
    axes[0, 0].set_ylabel("Applicants")
    axes[0, 0].grid(axis="y", linestyle="--")

    for ax, col, title, cap in [
        (axes[0, 1], "debt_to_income_ratio", "Debt-to-Income Ratio by Outcome", 1.2),
        (axes[1, 0], "credit_utilization", "Credit Utilization by Outcome", 1.2),
        (axes[1, 1], "on_time_payment_rate", "On-Time Payment Rate by Outcome", 1.0),
    ]:
        good_vals = enriched.loc[enriched[TARGET_COLUMN] == 1, col].dropna().clip(upper=cap)
        bad_vals = enriched.loc[enriched[TARGET_COLUMN] == 0, col].dropna().clip(upper=cap)
        ax.hist(bad_vals, bins=26, alpha=0.62, color=PALETTE["bad"], label="High Risk (0)", density=True)
        ax.hist(good_vals, bins=26, alpha=0.62, color=PALETTE["good"], label="Creditworthy (1)", density=True)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(frameon=True)
        ax.grid(axis="y", linestyle="--")

    fig.suptitle("Exploratory Financial Profile Analysis", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_overview.png", bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    """Run full training pipeline and persist artifacts."""
    if not DATA_PATH.exists():
        print(f"Dataset not found at {DATA_PATH}. Generating synthetic dataset...")
        df = save_dataset(DATA_PATH, n_samples=5000, seed=42)
    else:
        df = pd.read_csv(DATA_PATH)

    X = df[RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipelines = build_pipelines()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    y_test_np = y_test.to_numpy()
    test_probabilities: dict[str, list[float]] = {}

    print(f"Training on {len(X_train):,} samples | Evaluating on {len(X_test):,} samples")
    print(f"Creditworthy rate — Train: {y_train.mean():.1%} | Test: {y_test.mean():.1%}\n")

    for name, pipeline in pipelines.items():
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        test_probabilities[name] = [round(float(p), 5) for p in y_prob]

        fpr, tpr, roc_thr = roc_curve(y_test_np, y_prob)
        prec_c, rec_c, pr_thr = precision_recall_curve(y_test_np, y_prob)
        cm = confusion_matrix(y_test_np, y_pred)
        report = classification_report(y_test_np, y_pred, target_names=["High Risk", "Creditworthy"], output_dict=True)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test_np, y_pred)), 4),
            "precision": round(float(precision_score(y_test_np, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test_np, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test_np, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test_np, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test_np, y_prob)), 4),
            "cv_roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores["test_roc_auc"].std()), 4),
            "cv_f1_mean": round(float(cv_scores["test_f1"].mean()), 4),
            "cv_f1_std": round(float(cv_scores["test_f1"].std()), 4),
        }

        joblib.dump(pipeline, MODELS_DIR / MODEL_FILE_MAP[name])

        results[name] = {
            "file": MODEL_FILE_MAP[name],
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "roc_curve": downsample_curve(fpr, tpr, roc_thr),
            "pr_curve": downsample_curve(prec_c, rec_c, pr_thr),
            "feature_importance": extract_feature_importance(pipeline, name),
            "threshold_table": compute_threshold_table(y_test_np, y_prob),
        }

        print(
            f"{name:20s} | Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f} (CV: {metrics['cv_roc_auc_mean']:.4f}±{metrics['cv_roc_auc_std']:.4f})"
        )

    best_model_name = max(results, key=lambda n: results[n]["metrics"]["roc_auc"])
    best_src = MODELS_DIR / MODEL_FILE_MAP[best_model_name]
    joblib.dump(joblib.load(best_src), MODELS_DIR / "best_model.joblib")
    print(f"\nBest model by ROC-AUC: {best_model_name} ({results[best_model_name]['metrics']['roc_auc']:.4f})")

    save_plots(df, results, best_model_name)

    metadata = {
        "project": "Credit Scoring Model",
        "dataset": {
            "path": str(DATA_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "n_samples": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "positive_rate": round(float(y.mean()), 4),
            "missing_counts": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        },
        "features": {
            "raw_numeric": RAW_NUMERIC_FEATURES,
            "raw_categorical": RAW_CATEGORICAL_FEATURES,
            "engineered": ENGINEERED_FEATURES,
        },
        "best_model": best_model_name,
        "models": results,
        "test_y_true": y_test_np.tolist(),
        "test_probabilities": test_probabilities,
    }

    meta_path = MODELS_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved models, metadata ({meta_path.name}), and 6 charts to {REPORTS_DIR}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
