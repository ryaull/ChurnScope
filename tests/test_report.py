"""Tests for churnscope.report.

The renderer's contract is that it quotes `metrics.json` and invents
nothing, so these tests feed it a hand-built report and check the numbers
come out verbatim — and, importantly, that a synthetic run is labelled.
"""

from __future__ import annotations

import json

import pytest

from churnscope import report


def _summary(**overrides: float) -> dict:
    base = {
        "roc_auc": 0.8,
        "pr_auc": 0.6,
        "brier": 0.15,
        "precision": 0.5,
        "recall": 0.7,
        "f1": 0.58,
        "accuracy": 0.74,
    }
    base.update(overrides)
    return {k: {"mean": v, "std": 0.01} for k, v in base.items()}


def _point(threshold: float) -> dict:
    return {
        "threshold": threshold,
        "precision": 0.55,
        "recall": 0.72,
        "f1": 0.62,
        "accuracy": 0.77,
        "true_negatives": 800,
        "false_positives": 200,
        "false_negatives": 100,
        "true_positives": 309,
    }


def _fake_report(synthetic: bool = False) -> dict:
    return {
        "generated_at": "2026-12-16T00:00:00+00:00",
        "environment": {
            "python": "3.12.0",
            "scikit_learn": "1.9.1",
            "pandas": "3.0.0",
            "numpy": "2.5.0",
        },
        "data": {
            "rows": 7043,
            "churn_rate": 0.2654,
            "train_rows": 5634,
            "holdout_rows": 1409,
            "model_columns": 30,
            "encoded_columns": 65,
            "synthetic": synthetic,
        },
        "protocol": {
            "holdout_fraction": 0.2,
            "cv_folds": 5,
            "random_state": 42,
            "selection_metric": "mean cross-validated ROC-AUC (ties on PR-AUC)",
            "threshold_selection": "F1-maximising cut on out-of-fold predictions",
        },
        "models": [
            {
                "name": "baseline_majority",
                "estimator": "DummyClassifier",
                "note": "Majority-class floor, present for reference only.",
                "cv_summary": _summary(roc_auc=0.5, pr_auc=0.2653, recall=0.0, f1=0.0),
            },
            {
                "name": "logistic_regression",
                "estimator": "LogisticRegression",
                "note": "Linear, interpretable and cheap to serve in production.",
                "cv_summary": _summary(roc_auc=0.8468),
            },
            {
                "name": "random_forest",
                "estimator": "RandomForestClassifier",
                "note": "Bagged trees that capture interactions without tuning.",
                "cv_summary": _summary(roc_auc=0.8432),
            },
        ],
        "selected_model": {
            "name": "logistic_regression",
            "reason": "highest mean CV ROC-AUC (0.8468)",
            "operating_threshold": 0.59,
            "out_of_fold_f1_at_threshold": 0.638,
            "cv_summary": _summary(roc_auc=0.8468),
            "holdout": {
                "roc_auc": 0.8447,
                "pr_auc": 0.6506,
                "brier": 0.166,
                "at_default_threshold": _point(0.5),
                "at_selected_threshold": _point(0.59),
            },
        },
    }


@pytest.fixture(scope="module")
def rendered() -> str:
    return report.render(_fake_report())


def test_quotes_the_headline_numbers_verbatim(rendered: str) -> None:
    assert "0.8447" in rendered  # holdout ROC-AUC
    assert "0.8468" in rendered  # selected CV ROC-AUC
    assert "0.2654" in rendered  # churn rate
    assert "1,409" in rendered  # holdout size


def test_marks_the_selected_model(rendered: str) -> None:
    assert "`logistic_regression` **(selected)**" in rendered
    assert "`random_forest` **(selected)**" not in rendered


def test_lists_every_candidate(rendered: str) -> None:
    for name in ("baseline_majority", "logistic_regression", "random_forest"):
        assert f"`{name}`" in rendered


def test_states_the_majority_accuracy_floor(rendered: str) -> None:
    """1 - 0.2654 = 0.7346 — the number that makes accuracy useless here."""
    assert "0.7346" in rendered


def test_reports_both_operating_points(rendered: str) -> None:
    assert "0.50 (default)" in rendered
    assert "0.59 (selected" in rendered


def test_admits_the_margin_is_within_noise(rendered: str) -> None:
    """The candidates differ by less than a fold standard deviation; the
    write-up must not oversell the winner."""
    assert "not meaningfully distinguishable" in rendered


def test_real_run_carries_no_synthetic_warning(rendered: str) -> None:
    assert "SYNTHETIC" not in rendered


def test_synthetic_run_is_labelled_in_bold_at_the_top() -> None:
    text = report.render(_fake_report(synthetic=True))
    assert "**These numbers come from SYNTHETIC data.**" in text
    assert text.index("SYNTHETIC") < text.index("## How this was measured")


def test_importance_section_is_optional(rendered: str) -> None:
    assert "## What the model keyed on" not in rendered

    with_importance = _fake_report()
    with_importance["selected_model"]["top_features"] = {
        "kind": "abs_coefficient",
        "caveat": "Superseded by day 4 SHAP.",
        "features": [{"feature": "tenure_bucket_0-6", "value": 0.91234}],
    }
    text = report.render(with_importance)
    assert "## What the model keyed on" in text
    assert "tenure_bucket_0-6" in text


def test_write_report_round_trips_through_disk(tmp_path) -> None:
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(_fake_report()), encoding="utf-8")
    out = tmp_path / "MODELS.md"
    report.write_report(metrics, out)
    assert "0.8447" in out.read_text(encoding="utf-8")


def test_missing_metrics_file_says_how_to_make_one(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="churnscope.train"):
        report.load_metrics(tmp_path / "nope.json")
