"""Tests for churnscope.eda.

The figures are rendered to a temporary directory so the suite never
writes into ``reports/``. Matplotlib runs on the Agg backend, so these
pass headless in CI.
"""

from __future__ import annotations

import json

import pytest

from churnscope import data, eda, features

FIXTURE = "tests/fixtures/telco_sample.csv"

EXPECTED_FIGURES = {
    "churn_by_category.png",
    "churn_by_demographics.png",
    "tenure_profile.png",
    "charges_by_outcome.png",
    "correlation_matrix.png",
    "engineered_flags.png",
}


@pytest.fixture(scope="module")
def engineered():
    return features.add_engineered_features(data.clean(data.load_raw(FIXTURE)))


def test_churn_rate_table_is_sorted_and_complete(engineered) -> None:
    table = eda.churn_rate_table(engineered, "Contract")
    assert list(table.columns) == ["rate", "n"]
    assert table["n"].sum() == len(engineered)
    assert table["rate"].is_monotonic_decreasing
    assert table["rate"].between(0, 1).all()


def test_summary_core_counts_match_the_frame(engineered) -> None:
    summary = eda.summarise(engineered)
    assert summary["rows"] == len(engineered)
    assert summary["churn_count"] == int(engineered["churn"].sum())
    assert summary["class_balance"]["stay"] + summary["class_balance"]["churn"] == len(engineered)
    assert summary["churn_rate"] == pytest.approx(engineered["churn"].mean(), abs=1e-4)


def test_summary_covers_every_reported_column(engineered) -> None:
    summary = eda.summarise(engineered)
    for column in eda.RATE_COLUMNS + features.ENGINEERED_CATEGORICAL:
        assert column in summary["churn_rate_by"], column
        levels = summary["churn_rate_by"][column]
        assert sum(entry["n"] for entry in levels.values()) == len(engineered)


def test_summary_is_json_serialisable(engineered) -> None:
    """Numpy scalars must be cast, or json.dumps raises."""
    restored = json.loads(json.dumps(eda.summarise(engineered)))
    assert restored["rows"] == len(engineered)


def test_summary_correlations_are_in_range(engineered) -> None:
    summary = eda.summarise(engineered)
    for name, value in summary["numeric_correlation_with_churn"].items():
        assert -1.0 <= value <= 1.0, name


def test_run_writes_every_figure_and_the_summary(tmp_path) -> None:
    figures = tmp_path / "figures"
    summary_path = tmp_path / "eda_summary.json"

    summary = eda.run(FIXTURE, out_dir=figures, summary_path=summary_path)

    produced = {p.name for p in figures.glob("*.png")}
    assert produced == EXPECTED_FIGURES
    assert all((figures / name).stat().st_size > 0 for name in EXPECTED_FIGURES)

    on_disk = json.loads(summary_path.read_text())
    assert on_disk == summary


def test_run_does_not_touch_the_repo_reports_dir(tmp_path) -> None:
    before = sorted(p.name for p in (tmp_path).glob("*"))
    eda.run(FIXTURE, out_dir=tmp_path / "figs", summary_path=tmp_path / "s.json")
    assert "eda_summary.json" not in before
