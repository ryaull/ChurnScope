"""Tests for the dashboard's testable surface.

A Streamlit script cannot be asserted on without a browser, which is exactly
why every computation lives in :mod:`churnscope.explain_live` and only layout
and the two chart specifications live in :mod:`churnscope.dashboard`. What is
checked here is what can break silently: the chart specs (a mis-specified
colour domain paints "toward churn" in the staying colour and no exception is
raised), the palette table, and the small pure helpers.
"""

from __future__ import annotations

import pandas as pd
import pytest

from churnscope import config, dashboard, features, serving

CASE = {
    "churn_probability": 0.812,
    "threshold": 0.59,
    "will_churn": True,
    "risk_band": "critical",
    "base_log_odds": -0.7438,
    "total_log_odds": 1.4651,
    "drivers": [
        {
            "driver": "tenure_profile",
            "label": "Tenure",
            "note": "tenure + its bucket.",
            "values": {"tenure": 2, "tenure_bucket": "0-6", "is_new_customer": "Yes"},
            "shap_log_odds": 1.3789,
            "direction": "toward churn",
        },
        {
            "driver": "price",
            "label": "Price (all charge columns)",
            "note": "summed.",
            "values": {"MonthlyCharges": 95.0},
            "shap_log_odds": -1.0412,
            "direction": "toward staying",
        },
    ],
}


# --------------------------------------------------------------------------
# palette
# --------------------------------------------------------------------------
def test_both_theme_modes_define_the_same_roles():
    light, dark = dashboard.PALETTE["light"], dashboard.PALETTE["dark"]
    assert set(light) == set(dark)
    assert set(light) >= {"churn", "stay", "predicted", "actual", "axis"}


def test_theme_colors_defaults_to_light_outside_a_browser():
    assert dashboard.theme_colors() == dashboard.PALETTE["light"]


def test_theme_colors_follows_a_dark_viewer(monkeypatch):
    class _Theme:
        type = "dark"

    class _Context:
        theme = _Theme()

    monkeypatch.setattr(dashboard.st, "context", _Context(), raising=False)
    assert dashboard.theme_colors() == dashboard.PALETTE["dark"]


def test_every_risk_band_has_an_icon():
    """serving.risk_band must never return a band the UI cannot label."""
    bands = {serving.risk_band(p, 0.59) for p in (0.0, 0.2, 0.4, 0.6, 0.9, 1.0)}
    assert bands <= set(dashboard.BAND_ICONS)
    assert bands == {"low", "medium", "high", "critical"}


def test_cohort_columns_exist_after_scoring():
    """A typo here would be an empty dropdown entry at runtime."""
    known = set(config.FEATURES) | set(features.ENGINEERED_FEATURES)
    missing = [c for c in dashboard.COHORT_COLUMNS if c not in known]
    assert not missing


# --------------------------------------------------------------------------
# driver chart
# --------------------------------------------------------------------------
def test_driver_frame_preserves_order_and_renders_values():
    frame = dashboard.driver_frame(CASE)
    assert list(frame.columns) == ["driver", "shap_log_odds", "direction", "values"]
    assert frame["driver"].tolist() == ["Tenure", "Price (all charge columns)"]
    assert "tenure=2" in frame.loc[0, "values"]


def test_driver_chart_maps_direction_to_the_diverging_pair():
    colors = dashboard.PALETTE["light"]
    spec = dashboard.driver_chart(dashboard.driver_frame(CASE), colors).to_dict()
    bars = spec["layer"][0]
    scale = bars["encoding"]["color"]["scale"]
    assert scale["domain"] == ["toward churn", "toward staying"]
    assert scale["range"] == [colors["churn"], colors["stay"]]


def test_driver_chart_keeps_the_given_order_and_labels_every_bar():
    spec = dashboard.driver_chart(dashboard.driver_frame(CASE), dashboard.PALETTE["dark"]).to_dict()
    bars, positive, negative = spec["layer"]
    assert bars["encoding"]["y"]["sort"] is None
    for layer in (positive, negative):
        assert layer["mark"]["type"] == "text"
        assert layer["encoding"]["text"]["field"] == "shap_log_odds"
    # Separate layers per sign so a value label never lands on top of its bar.
    assert positive["mark"]["align"] == "left"
    assert negative["mark"]["align"] == "right"
    assert positive["mark"]["dx"] > 0 > negative["mark"]["dx"]


def test_driver_chart_carries_a_hover_layer():
    spec = dashboard.driver_chart(
        dashboard.driver_frame(CASE), dashboard.PALETTE["light"]
    ).to_dict()
    tooltip_fields = {t["field"] for t in spec["layer"][0]["encoding"]["tooltip"]}
    assert {"driver", "shap_log_odds", "direction", "values"} <= tooltip_fields


# --------------------------------------------------------------------------
# cohort chart
# --------------------------------------------------------------------------
@pytest.fixture
def rates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Contract": ["Month-to-month", "One year", "Two year"],
            "customers": [3875, 1473, 1695],
            "mean_predicted": [0.41, 0.14, 0.05],
            "actual_rate": [0.427, 0.113, 0.028],
        }
    )


def test_cohort_chart_shows_two_named_series(rates):
    colors = dashboard.PALETTE["light"]
    spec = dashboard.cohort_chart(rates, "Contract", colors).to_dict()
    scale = spec["layer"][0]["encoding"]["color"]["scale"]
    assert scale["domain"] == ["Mean predicted", "Actual churn rate"]
    assert scale["range"] == [colors["predicted"], colors["actual"]]
    assert spec["layer"][0]["encoding"]["color"]["legend"]["orient"] == "top"


def test_cohort_chart_handles_unlabelled_data(rates):
    """Without labels there is one series, so there is one colour."""
    spec = dashboard.cohort_chart(
        rates.drop(columns=["actual_rate"]), "Contract", dashboard.PALETTE["light"]
    ).to_dict()
    scale = spec["layer"][0]["encoding"]["color"]["scale"]
    assert scale["domain"] == ["Mean predicted"]
    assert len(scale["range"]) == 1


def test_cohort_chart_rejects_a_missing_column(rates):
    with pytest.raises(KeyError):
        dashboard.cohort_chart(rates, "not_a_column", dashboard.PALETTE["light"])


# --------------------------------------------------------------------------
# report rendering
# --------------------------------------------------------------------------
def test_inline_figures_drops_image_tags_only():
    markdown = "\n".join(
        [
            "# Title",
            "",
            "![a figure](figures/churn_by_contract.png)",
            "Prose that mentions ![brackets] inline stays.",
            "",
            "| col | value |",
        ]
    )
    out = dashboard._inline_figures(markdown)
    assert "churn_by_contract.png" not in out
    assert "# Title" in out
    assert "brackets" in out
    assert "| col | value |" in out
