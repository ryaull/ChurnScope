"""Tests for churnscope.explain_report.

The renderer's only job is to put numbers from ``shap_summary.json`` into
prose without changing them. So these tests check exactly that: a figure
that appears in the document must appear in the JSON, a synthetic run must
be labelled as one, and a failed reproduction check must not be rendered as
a passing one.
"""

from __future__ import annotations

import json

import pytest

from churnscope import explain_report


def _summary(**overrides) -> dict:
    """A minimal but complete summary, shaped like a real run."""
    base = {
        "generated_at": "2026-12-17T09:00:00+00:00",
        "environment": {"shap": "0.54.1", "scikit_learn": "1.9.1"},
        "model": {
            "name": "logistic_regression",
            "operating_threshold": 0.59,
            "explainer": "linear",
            "units": "log-odds",
            "base_log_odds": -0.3381,
            "base_probability": 0.4163,
        },
        "reproduction_check": {
            "day3_reported_holdout_roc_auc": 0.8447,
            "refit_holdout_roc_auc": 0.8447,
            "absolute_difference": 0.0,
            "tolerance": 0.005,
            "within_tolerance": True,
        },
        "data": {
            "explained_rows": 1409,
            "holdout_rows": 1409,
            "encoded_columns": 65,
            "model_features": 30,
            "synthetic": False,
        },
        "validity": {"max_additivity_error_log_odds": 0.0},
        "caveats": ["a caveat"],
        "feature_importance": [
            {
                "feature": "tenure",
                "encoded_columns": 1,
                "mean_abs_shap": 0.5232,
                "mean_shap": -0.0397,
                "max_abs_shap": 1.0028,
            },
            {
                "feature": "charge_delta",
                "encoded_columns": 1,
                "mean_abs_shap": 0.03611,
                "mean_shap": -0.004,
                "max_abs_shap": 0.3548,
            },
        ],
        "level_effects": [
            {
                "column": "Contract_Two year",
                "type": "one_hot",
                "customers_with_level": 336,
                "share_with_level": 0.2385,
                "mean_abs_shap": 0.2102,
                "mean_shap_when_active": -0.5254,
                "direction_when_active": "toward staying",
            },
            {
                "column": "tenure",
                "type": "numeric",
                "mean_abs_shap": 0.5232,
                "mean_shap_low_quartile": 0.6505,
                "mean_shap_high_quartile": -0.8419,
                "high_value_direction": "toward staying",
            },
        ],
        "redundancy_analysis": {
            "redundant_pairs": [
                {
                    "group": "fiber_internet",
                    "columns": ["InternetService_Fiber optic", "is_fiber_Yes"],
                    "per_column_mean_abs_shap": [0.20742, 0.20742],
                    "evenly_split": True,
                    "customers_with_level": 613,
                    "combined_mean_shap_when_active": 0.4432,
                    "direction_when_active": "toward churn",
                }
            ],
            "price_block": {
                "columns": ["MonthlyCharges"],
                "mean_shap_cheapest_quartile": 1.3331,
                "mean_shap_priciest_quartile": -1.0386,
                "priciest_quartile_direction": "toward staying",
                "mean_monthly_charges_cheapest_quartile": 21.88,
                "mean_monthly_charges_priciest_quartile": 100.17,
            },
        },
        "price_sign_check": {
            "marginal": {
                "mean_monthly_charges_churned": 74.44,
                "mean_monthly_charges_stayed": 61.27,
            },
            "by_charge_quartile": {
                "all_customers": [
                    {
                        "quartile": 1,
                        "customers": 1762,
                        "mean_monthly_charges": 22.23,
                        "churn_rate": 0.112,
                    },
                    {
                        "quartile": 2,
                        "customers": 1758,
                        "mean_monthly_charges": 100.9,
                        "churn_rate": 0.329,
                    },
                ],
                "within_internet_tier": {
                    "Fiber optic": [
                        {
                            "quartile": 1,
                            "customers": 781,
                            "mean_monthly_charges": 74.91,
                            "churn_rate": 0.557,
                        },
                        {
                            "quartile": 2,
                            "customers": 771,
                            "mean_monthly_charges": 107.71,
                            "churn_rate": 0.2633,
                        },
                    ]
                },
            },
            "top_minus_bottom_quartile_churn_rate": {
                "all_customers": 0.2164,
                "Fiber optic": -0.2937,
            },
            "verdict": {
                "marginal_direction": "churn rises with price",
                "conditional_direction": "churn falls with price in every internet tier",
                "sign_reverses_within_tier": True,
            },
        },
        "cases": [
            {
                "label": "highest predicted risk",
                "predicted_probability": 0.9632,
                "actual_churn": 1,
                "base_log_odds": -0.3381,
                "total_log_odds": 3.2662,
                "drivers": [
                    {
                        "feature": "tenure",
                        "value": 1,
                        "shap_log_odds": 0.7032,
                        "direction": "toward churn",
                    }
                ],
            }
        ],
    }
    base.update(overrides)
    return base


def test_headline_numbers_reach_the_document() -> None:
    text = explain_report.render(_summary())
    for expected in ("0.8447", "1409", "logistic_regression", "0.5232", "+0.4432", "74.44"):
        assert expected in text, f"{expected!r} missing from the report"


def test_synthetic_run_is_labelled_before_anything_else() -> None:
    summary = _summary()
    summary["data"] = {**summary["data"], "synthetic": True}
    text = explain_report.render(summary)
    assert "synthetic data" in text
    banner = text.index("synthetic data")
    assert banner < text.index("## Which features carry the weight")


def test_real_run_carries_no_synthetic_banner() -> None:
    assert "⚠" not in explain_report.render(_summary())


def test_failed_reproduction_is_reported_as_a_failure() -> None:
    """The one thing the renderer must never do is smooth over a mismatch."""
    summary = _summary()
    summary["reproduction_check"] = {
        **summary["reproduction_check"],
        "refit_holdout_roc_auc": 0.5,
        "absolute_difference": 0.3447,
        "within_tolerance": False,
    }
    text = explain_report.render(summary)
    assert "**outside**" in text
    assert "different model" in text
    assert "not a lookalike" not in text


def test_the_null_control_is_compared_against_the_strongest_feature() -> None:
    text = explain_report.render(_summary())
    assert "known-null control" in text
    # 0.5232 / 0.03611 = 14.5 -> "14x less"
    assert "14× less" in text


def test_caveats_are_all_rendered() -> None:
    summary = _summary()
    summary["caveats"] = ["first caveat", "second caveat"]
    text = explain_report.render(summary)
    assert "- first caveat" in text
    assert "- second caveat" in text


def test_report_separates_correlation_from_causation_explicitly() -> None:
    text = explain_report.render(_summary())
    assert "causal claim" in text


def test_missing_summary_file_names_the_command_that_creates_it(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="churnscope.explain"):
        explain_report.load_summary(tmp_path / "nope.json")


def test_write_report_round_trips_through_disk(tmp_path) -> None:
    summary_path = tmp_path / "shap_summary.json"
    summary_path.write_text(json.dumps(_summary()), encoding="utf-8")
    out = tmp_path / "EXPLAINABILITY.md"
    written = explain_report.write_report(summary_path, out)
    assert written == out
    assert out.read_text(encoding="utf-8").startswith("# What the model is actually looking at")


def test_every_figure_referenced_exists_in_the_repo() -> None:
    """A broken image link is the usual way a generated report rots."""
    from churnscope import config

    text = explain_report.render(_summary())
    referenced = [
        line.split("(figures/")[1].split(")")[0]
        for line in text.splitlines()
        if "(figures/" in line
    ]
    assert referenced
    for name in referenced:
        assert (config.FIGURES_DIR / name).exists(), f"{name} is referenced but not committed"
