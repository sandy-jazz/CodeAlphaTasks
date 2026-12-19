"""Automated verification tests for feature engineering, models, and Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import ENGINEERED_FEATURES, RAW_CATEGORICAL_FEATURES, RAW_NUMERIC_FEATURES, engineer_features  # noqa: E402


def test_feature_engineering_outputs() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "credit_data.csv").head(20)
    enriched = engineer_features(df)
    for col in ENGINEERED_FEATURES:
        assert col in enriched.columns, f"Missing engineered feature: {col}"
    # Spot-check non-negative bounds
    assert (enriched["credit_utilization"].dropna() >= 0).all()
    assert (enriched["weighted_delinquency_score"] >= 0).all()
    assert (enriched["estimated_new_monthly_payment"] > 0).all()


def test_models_and_metadata() -> None:
    meta = json.loads((PROJECT_ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["best_model"] in meta["models"]
    sample = pd.read_csv(PROJECT_ROOT / "data" / "credit_data.csv")[
        RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES
    ].head(10)

    for name, info in meta["models"].items():
        m = info["metrics"]
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            assert 0.0 <= m[key] <= 1.0, f"{name} invalid {key}: {m[key]}"
        pipe = joblib.load(PROJECT_ROOT / "models" / info["file"])
        probs = pipe.predict_proba(sample)[:, 1]
        assert probs.shape == (10,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Confirm static evaluation plots were generated
    expected_plots = [
        "model_comparison.png",
        "roc_curves.png",
        "precision_recall_curves.png",
        "confusion_matrices.png",
        "feature_importance.png",
        "eda_overview.png",
    ]
    for plot_name in expected_plots:
        plot_path = PROJECT_ROOT / "reports" / plot_name
        assert plot_path.exists() and plot_path.stat().st_size > 10_000, f"Missing/empty plot: {plot_name}"


def test_streamlit_views_render_cleanly() -> None:
    app_path = str(PROJECT_ROOT / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception, f"Default view raised: {at.exception}"

    # Switch preset profile on Credit predictor view
    at.segmented_control(key="preset_profile").set_value("High-risk applicant").run()
    assert not at.exception, f"High-risk preset raised: {at.exception}"

    # Exercise all remaining sidebar views
    for view_name in ["Model evaluation", "Feature engineering & EDA", "Batch scoring"]:
        at.radio(key="workspace_view").set_value(view_name).run()
        assert not at.exception, f"View '{view_name}' raised: {at.exception}"


if __name__ == "__main__":
    test_feature_engineering_outputs()
    print("PASS: test_feature_engineering_outputs")
    test_models_and_metadata()
    print("PASS: test_models_and_metadata")
    test_streamlit_views_render_cleanly()
    print("PASS: test_streamlit_views_render_cleanly")
