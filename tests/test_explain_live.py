"""Tests for the serving-time explanation path.

Everything here runs offline against the tracked 30-row fixture and the tiny
fixture-trained model from ``conftest.py``. No test asserts a probability or
an effect size — 30 rows cannot support a claim about customers. What is
asserted is mechanics, and in particular the two properties a dashboard can
silently get wrong while looking entirely plausible:

* the waterfall adds up to the prediction it is drawn beside, and
* folding redundant columns onto drivers neither loses nor double-counts a
  contribution.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from churnscope import config, explain, explain_live, features, serving
from churnscope.schemas import CustomerRecord

FIXTURE_CSV = "tests/fixtures/telco_sample.csv"


# --------------------------------------------------------------------------
# driver grouping
# --------------------------------------------------------------------------
def test_driver_groups_reference_real_features():
    known = set(features.MODEL_FEATURES)
    for group, members in explain_live.DRIVER_GROUPS.items():
        unknown = [m for m in members if m not in known]
        assert not unknown, f"{group} names non-features: {unknown}"


def test_no_feature_belongs_to_two_groups():
    seen: dict[str, str] = {}
    for group, members in explain_live.DRIVER_GROUPS.items():
        for member in members:
            assert member not in seen, f"{member} is in both {seen[member]} and {group}"
            seen[member] = group


def test_group_names_do_not_collide_with_feature_names():
    """A driver named after a feature it contains would be ambiguous."""
    overlap = set(explain_live.DRIVER_GROUPS) & set(features.MODEL_FEATURES)
    assert not overlap, f"driver groups shadow model features: {sorted(overlap)}"


def test_every_group_has_a_label_and_a_note():
    for group in explain_live.DRIVER_GROUPS:
        assert explain_live.GROUP_LABELS.get(group)
        assert explain_live.GROUP_NOTES.get(group)


def test_grouping_matches_day4_redundant_sets():
    """The pairs day 4 measured must land in one driver, not two."""
    for columns in explain.REDUNDANT_GROUPS.values():
        sources = {
            explain.source_feature(
                column,
                list(features.MODEL_NUMERIC_FEATURES),
                list(features.MODEL_CATEGORICAL_FEATURES),
            )
            for column in columns
        }
        drivers = {explain_live.driver_name(s) for s in sources}
        assert len(drivers) == 1, f"{columns} split across drivers {drivers}"


def test_price_block_is_one_driver():
    drivers = {explain_live.driver_name(c) for c in explain.PRICE_COLUMNS}
    assert drivers == {"price"}


def test_ungrouped_feature_is_its_own_driver():
    assert explain_live.driver_name("TechSupport") == "TechSupport"
    assert explain_live.driver_label("TechSupport") == "TechSupport"
    assert explain_live.driver_label("price") == "Price (all charge columns)"


# --------------------------------------------------------------------------
# background
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fixture_background() -> explain_live.Background:
    return explain_live.load_background(FIXTURE_CSV)


def test_background_from_real_csv_is_model_ready(fixture_background):
    assert list(fixture_background.frame.columns) == features.MODEL_FEATURES
    assert fixture_background.rows == len(fixture_background.frame) == 30
    assert fixture_background.synthetic is False
    assert fixture_background.caveat is None
    assert FIXTURE_CSV in fixture_background.origin


def test_background_keeps_labels_for_the_cohort_view(fixture_background):
    assert fixture_background.labels is not None
    assert set(fixture_background.labels.unique()) <= {0, 1}
    assert len(fixture_background.labels) == fixture_background.rows


def test_background_samples_down_to_n_rows():
    background = explain_live.load_background(FIXTURE_CSV, n_rows=7)
    assert background.rows == 7
    assert len(background.frame) == 7


def test_background_sampling_is_deterministic():
    first = explain_live.load_background(FIXTURE_CSV, n_rows=9)
    second = explain_live.load_background(FIXTURE_CSV, n_rows=9)
    pd.testing.assert_frame_equal(first.frame, second.frame)


def test_background_rejects_nonsense_size():
    with pytest.raises(ValueError, match="n_rows must be positive"):
        explain_live.load_background(FIXTURE_CSV, n_rows=0)


def test_explicit_missing_path_is_an_error_not_a_fallback(tmp_path):
    """Naming a file that isn't there must never yield invented customers."""
    with pytest.raises(FileNotFoundError):
        explain_live.load_background(tmp_path / "absent.csv")


def test_synthetic_fallback_is_flagged_and_explains_itself(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RAW_CSV", tmp_path / "nothing-here.csv")
    background = explain_live.load_background(n_rows=50)
    assert background.synthetic is True
    assert background.rows == 50
    assert background.caveat is not None
    assert "SYNTHETIC" in background.caveat
    assert "churnscope.data fetch" in background.caveat


# --------------------------------------------------------------------------
# explanation
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def explained(bundle, fixture_background, fixture_records):
    return explain_live.score_and_explain(bundle, fixture_records[:5], fixture_background, top=6)


def test_explanation_reports_its_provenance(explained, fixture_background):
    assert explained["model_name"] == "logistic_regression"
    assert explained["explainer"] == "linear"
    assert explained["background_rows"] == fixture_background.rows
    assert explained["synthetic_background"] is False
    assert FIXTURE_CSV in explained["background_origin"]


def test_additivity_holds_for_served_records(explained):
    """base + sum(contributions) reproduces the model's own logit."""
    assert explained["additivity_error"] < 1e-6


def test_one_case_per_record(explained, fixture_records):
    assert len(explained["cases"]) == 5
    for case in explained["cases"]:
        assert set(case) >= {
            "churn_probability",
            "threshold",
            "will_churn",
            "risk_band",
            "base_log_odds",
            "total_log_odds",
            "drivers",
        }
    assert [c["customer_id"] for c in explained["cases"]] == [
        r.get(config.ID_COLUMN) for r in fixture_records[:5]
    ]


def test_probabilities_match_the_serving_path(bundle, fixture_background, fixture_records):
    """The number shown beside an explanation is the number the API returns."""
    records = fixture_records[:5]
    direct = serving.predict(bundle, records)
    explained = explain_live.score_and_explain(bundle, records, fixture_background)
    assert [c["churn_probability"] for c in explained["cases"]] == [
        p["churn_probability"] for p in direct
    ]
    assert [c["risk_band"] for c in explained["cases"]] == [p["risk_band"] for p in direct]


def test_waterfall_total_reproduces_the_prediction(explained):
    """total_log_odds, pushed through the logistic link, is the probability.

    This is the property that makes the chart honest: a waterfall whose bars
    sum to something other than the prediction beside it is a drawing, not an
    explanation. It holds here because the selected model is a logistic
    regression, so the link is exactly the sigmoid.
    """
    for case in explained["cases"]:
        recovered = 1.0 / (1.0 + math.exp(-case["total_log_odds"]))
        assert recovered == pytest.approx(case["churn_probability"], abs=1e-4)


def test_grouping_preserves_the_total(bundle, fixture_background, fixture_records):
    """Folding columns onto drivers must not lose or duplicate contribution."""
    records = fixture_records[:3]
    X = serving.to_feature_frame(records)
    shap_result = explain.compute_shap(bundle.pipeline, X, fixture_background.frame)
    for row in range(len(records)):
        grouped = explain_live._grouped_contributions(shap_result, row)
        assert sum(grouped.values()) == pytest.approx(
            float(shap_result["values"][row].sum()), abs=1e-9
        )


def test_drivers_are_ranked_by_absolute_effect(explained):
    for case in explained["cases"]:
        magnitudes = [abs(d["shap_log_odds"]) for d in case["drivers"]]
        assert magnitudes == sorted(magnitudes, reverse=True)


def test_top_limits_the_driver_list(bundle, fixture_background, fixture_records):
    explained = explain_live.score_and_explain(
        bundle, fixture_records[:1], fixture_background, top=3
    )
    assert len(explained["cases"][0]["drivers"]) == 3


def test_redundant_columns_are_never_listed_separately(explained):
    """No driver list may show is_fiber next to InternetService."""
    grouped_members = {m for members in explain_live.DRIVER_GROUPS.values() for m in members}
    for case in explained["cases"]:
        names = [d["driver"] for d in case["drivers"]]
        assert len(names) == len(set(names))
        assert not (set(names) & grouped_members)


def test_driver_entries_show_the_values_behind_them(explained):
    for case in explained["cases"]:
        for entry in case["drivers"]:
            members = explain_live.DRIVER_GROUPS.get(entry["driver"], [entry["driver"]])
            assert set(entry["values"]) == set(members)
            assert entry["direction"] in {"toward churn", "toward staying"}


def test_threshold_override_is_applied_and_echoed(bundle, fixture_background, fixture_records):
    explained = explain_live.score_and_explain(
        bundle, fixture_records[:4], fixture_background, threshold=0.2
    )
    for case in explained["cases"]:
        assert case["threshold"] == 0.2
        assert case["will_churn"] == (case["churn_probability"] >= 0.2)


def test_invalid_records_are_rejected_before_any_shap_work(bundle, fixture_background):
    with pytest.raises(serving.InvalidRecordError):
        explain_live.score_and_explain(bundle, [{"tenure": 1}], fixture_background)


# --------------------------------------------------------------------------
# cohort scoring
# --------------------------------------------------------------------------
def test_score_frame_adds_predictions_without_touching_inputs(bundle, fixture_frame):
    scored = explain_live.score_frame(bundle, fixture_frame)
    assert len(scored) == len(fixture_frame)
    assert {"churn_probability", "risk_band", "will_churn"} <= set(scored.columns)
    pd.testing.assert_frame_equal(
        scored[list(fixture_frame.columns)].reset_index(drop=True),
        fixture_frame.reset_index(drop=True),
        check_like=False,
    )


def test_score_frame_matches_record_by_record_serving(bundle, fixture_frame, fixture_records):
    scored = explain_live.score_frame(bundle, fixture_frame)
    direct = serving.predict(bundle, fixture_records)
    assert scored["churn_probability"].tolist() == [p["churn_probability"] for p in direct]


def test_score_frame_batches_past_the_serving_limit(bundle, fixture_frame):
    """More rows than MAX_BATCH_SIZE must be chunked, not rejected."""
    big = pd.concat([fixture_frame] * 40, ignore_index=True)
    assert len(big) > serving.MAX_BATCH_SIZE
    scored = explain_live.score_frame(bundle, big)
    assert len(scored) == len(big)
    # Identical rows must score identically regardless of which chunk they fell in.
    first_block = scored["churn_probability"].to_numpy()[: len(fixture_frame)]
    last_block = scored["churn_probability"].to_numpy()[-len(fixture_frame) :]
    assert (first_block == last_block).all()


def test_cohort_rates_reports_predicted_and_actual(bundle, fixture_frame):
    scored = explain_live.score_frame(bundle, fixture_frame)
    rates = explain_live.cohort_rates(scored, "Contract")
    assert list(rates.columns) == ["Contract", "customers", "mean_predicted", "actual_rate"]
    assert rates["customers"].sum() == len(fixture_frame)
    assert rates["mean_predicted"].is_monotonic_decreasing


def test_cohort_rates_omits_actuals_when_there_are_no_labels(bundle, fixture_frame):
    scored = explain_live.score_frame(bundle, fixture_frame).drop(columns=["churn"])
    rates = explain_live.cohort_rates(scored, "Contract")
    assert "actual_rate" not in rates.columns


def test_cohort_rates_rejects_an_unknown_column(bundle, fixture_frame):
    scored = explain_live.score_frame(bundle, fixture_frame)
    with pytest.raises(KeyError):
        explain_live.cohort_rates(scored, "not_a_column")


# --------------------------------------------------------------------------
# presets
# --------------------------------------------------------------------------
def test_presets_are_complete_records():
    for name, record in explain_live.PRESETS.items():
        assert set(record) == set(config.FEATURES), name


def test_presets_satisfy_the_published_api_contract():
    """A preset that the API would 422 is a broken starting point."""
    for name, record in explain_live.PRESETS.items():
        payload = {k: v for k, v in record.items() if v is not None}
        CustomerRecord.model_validate(payload), name


def test_presets_score_and_explain(bundle, fixture_background):
    explained = explain_live.score_and_explain(
        bundle, list(explain_live.PRESETS.values()), fixture_background
    )
    assert len(explained["cases"]) == len(explain_live.PRESETS)
    for case in explained["cases"]:
        assert 0.0 <= case["churn_probability"] <= 1.0
        assert case["drivers"]


def test_never_billed_preset_uses_the_tenure_zero_exemption():
    record = explain_live.PRESETS["Never billed (tenure 0)"]
    assert record["tenure"] == 0
    assert record["TotalCharges"] is None
    frame = serving.to_raw_frame([record])
    assert frame.loc[0, "TotalCharges"] == 0.0
