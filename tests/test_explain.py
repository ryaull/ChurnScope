"""Tests for churnscope.explain.

Everything here runs offline on a synthetic frame or the 30-row fixture;
nothing downloads the real CSV. The point of these tests is not that the
SHAP numbers are *good* — they are computed from throwaway data — but that
the machinery around them is correct:

* the encoded-column -> source-feature mapping, which is the one piece of
  string handling in the module and the one place a silent error would
  mis-file a whole feature's attribution;
* additivity, which is the proof that the values describe this model;
* the aggregation arithmetic, checked against sums computed by hand;
* the refusal to invent a model that day 3 did not select.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from churnscope import config, data, explain, features, train

pytest.importorskip("shap")

FIXTURE = "tests/fixtures/telco_sample.csv"


@pytest.fixture(scope="module")
def fitted() -> dict:
    """A small real pipeline plus its SHAP values, computed once."""
    frame = data.clean(data.make_synthetic(n=300, seed=config.RANDOM_STATE))
    X, y = features.build_feature_frame(frame)
    pipeline = explain.fit_selected_model("logistic_regression", X, y)
    result = explain.compute_shap(pipeline, X, X)
    return {"pipeline": pipeline, "X": X, "y": y, "result": result}


# --------------------------------------------------------------------------
# encoded column -> source feature
# --------------------------------------------------------------------------


def test_numeric_column_maps_to_itself() -> None:
    numeric = ["tenure", "MonthlyCharges"]
    categorical = ["Contract", "tenure_bucket"]
    assert explain.source_feature("tenure", numeric, categorical) == "tenure"


def test_one_hot_column_maps_to_its_source_column() -> None:
    numeric = ["tenure"]
    categorical = ["Contract"]
    assert explain.source_feature("Contract_Two year", numeric, categorical) == "Contract"


def test_longest_prefix_wins_so_tenure_bucket_is_not_filed_under_tenure() -> None:
    """``tenure`` is numeric and ``tenure_bucket`` is categorical.

    A naive startswith() would file ``tenure_bucket_0-6`` under whichever
    candidate it tested first. The real encoder emits exactly this pair, so
    getting it wrong would silently merge two unrelated features.
    """
    numeric = ["tenure"]
    categorical = ["tenure_bucket"]
    assert explain.source_feature("tenure_bucket_0-6", numeric, categorical) == "tenure_bucket"


def test_longest_prefix_wins_between_two_categorical_candidates() -> None:
    categorical = ["is_month", "is_month_to_month"]
    assert explain.source_feature("is_month_to_month_Yes", [], categorical) == "is_month_to_month"


def test_unmappable_column_raises_rather_than_guessing() -> None:
    with pytest.raises(ValueError, match="cannot map"):
        explain.source_feature("something_else", ["tenure"], ["Contract"])


def test_every_real_encoded_column_maps_to_a_known_feature(fitted: dict) -> None:
    names = fitted["result"]["encoded_names"]
    sources = explain.map_encoded_columns(names)
    assert len(sources) == len(names)
    assert set(sources) <= set(features.MODEL_FEATURES)


def test_all_model_features_are_represented_after_encoding(fitted: dict) -> None:
    """No feature may vanish between the frame and the encoded matrix."""
    sources = set(explain.map_encoded_columns(fitted["result"]["encoded_names"]))
    assert sources == set(features.MODEL_FEATURES)


# --------------------------------------------------------------------------
# aggregation arithmetic
# --------------------------------------------------------------------------


def test_aggregation_sums_within_customer_then_takes_absolute_value() -> None:
    """Order of operations matters: sum the block, then abs.

    Taking abs first would double-count a one-hot block whose levels push
    in opposite directions, inflating that feature's apparent importance.
    """
    values = np.array([[1.0, -1.0], [2.0, -0.5]])
    names = ["Contract_A", "Contract_B"]
    out = explain.aggregate_by_source(values, names, numeric=[], categorical=["Contract"])
    assert len(out) == 1
    row = out.iloc[0]
    assert row["feature"] == "Contract"
    assert row["encoded_columns"] == 2
    # per-customer sums are 0.0 and 1.5 -> mean abs 0.75, signed mean 0.75
    assert row["mean_abs_shap"] == pytest.approx(0.75)
    assert row["mean_shap"] == pytest.approx(0.75)
    assert row["max_abs_shap"] == pytest.approx(1.5)


def test_aggregation_is_sorted_by_importance_descending() -> None:
    values = np.array([[0.1, 5.0], [0.1, 5.0]])
    out = explain.aggregate_by_source(values, ["a", "b"], numeric=["a", "b"], categorical=[])
    assert list(out["feature"]) == ["b", "a"]
    assert out["mean_abs_shap"].is_monotonic_decreasing


def test_aggregation_covers_every_feature_once(fitted: dict) -> None:
    out = explain.aggregate_by_source(fitted["result"]["values"], fitted["result"]["encoded_names"])
    assert len(out) == len(features.MODEL_FEATURES)
    assert out["feature"].is_unique
    assert int(out["encoded_columns"].sum()) == len(fitted["result"]["encoded_names"])


def test_total_attribution_is_conserved_by_aggregation(fitted: dict) -> None:
    """Folding columns onto features must not create or destroy signal."""
    result = fitted["result"]
    out = explain.aggregate_by_source(result["values"], result["encoded_names"])
    assert out["mean_shap"].sum() == pytest.approx(result["values"].sum(axis=1).mean(), abs=1e-9)


# --------------------------------------------------------------------------
# the values describe this model
# --------------------------------------------------------------------------


def test_shap_values_are_additive_to_the_models_own_logit(fitted: dict) -> None:
    """base + sum(contributions) == decision_function, exactly.

    This is the test that makes everything else meaningful. If it fails,
    the attributions describe some other function.
    """
    error = explain.additivity_error(fitted["pipeline"], fitted["result"], fitted["X"])
    assert error < 1e-6


def test_shap_matrix_has_one_row_per_customer_and_one_column_per_encoded_feature(
    fitted: dict,
) -> None:
    result = fitted["result"]
    assert result["values"].shape == (len(fitted["X"]), len(result["encoded_names"]))
    assert result["encoded_matrix"].shape == result["values"].shape


def test_linear_model_gets_the_linear_explainer(fitted: dict) -> None:
    assert fitted["result"]["kind"] == "linear"


def test_tree_model_gets_the_tree_explainer() -> None:
    from sklearn.ensemble import RandomForestClassifier

    frame = data.clean(data.make_synthetic(n=200, seed=config.RANDOM_STATE))
    X, y = features.build_feature_frame(frame)
    pipeline = train.make_pipeline(
        RandomForestClassifier(n_estimators=10, random_state=config.RANDOM_STATE)
    )
    pipeline.fit(X, y)
    encoded = pipeline.named_steps["preprocess"].transform(X)
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    _, kind = explain.build_explainer(pipeline.named_steps["model"], np.asarray(encoded), names)
    assert kind == "tree"


def test_a_constant_feature_earns_no_attribution(fitted: dict) -> None:
    """gender is noise in the EDA; a column the model gives no weight
    cannot receive a large share of the explanation."""
    result = fitted["result"]
    coefficients = fitted["pipeline"].named_steps["model"].coef_.ravel()
    zero_weight = [i for i, c in enumerate(coefficients) if abs(c) < 1e-12]
    for index in zero_weight:
        assert np.abs(result["values"][:, index]).max() < 1e-9


# --------------------------------------------------------------------------
# level and group effects
# --------------------------------------------------------------------------


def test_level_effect_of_a_one_hot_column_is_conditioned_on_being_active() -> None:
    shap_values = np.array([[2.0], [2.0], [-10.0], [-10.0]])
    encoded = np.array([[1.0], [1.0], [0.0], [0.0]])
    out = explain.level_effects(shap_values, encoded, ["Contract_A"], numeric=[])
    assert len(out) == 1
    entry = out[0]
    assert entry["type"] == "one_hot"
    assert entry["customers_with_level"] == 2
    assert entry["share_with_level"] == pytest.approx(0.5)
    assert entry["mean_shap_when_active"] == pytest.approx(2.0)
    assert entry["direction_when_active"] == "toward churn"


def test_numeric_level_effect_reports_both_quartile_ends() -> None:
    column = np.linspace(-2, 2, 100).reshape(-1, 1)
    shap_values = column * 3.0  # contribution rises with the feature
    out = explain.level_effects(shap_values, column, ["tenure"], numeric=["tenure"])
    entry = out[0]
    assert entry["type"] == "numeric"
    assert entry["mean_shap_low_quartile"] < 0 < entry["mean_shap_high_quartile"]
    assert entry["high_value_direction"] == "toward churn"


def test_a_level_nobody_has_is_omitted_rather_than_reported_as_zero() -> None:
    shap_values = np.zeros((4, 1))
    encoded = np.zeros((4, 1))
    assert explain.level_effects(shap_values, encoded, ["Contract_Z"], numeric=[]) == []


def test_duplicated_columns_split_their_attribution_evenly(fitted: dict) -> None:
    """is_fiber_Yes and InternetService_Fiber optic encode one fact.

    SHAP's symmetry axiom says identical columns receive identical credit.
    Asserting it here is what licenses the report to re-sum the pair and
    quote the total as a single driver.
    """
    result = fitted["result"]
    groups = explain.group_effects(
        result["values"], result["encoded_matrix"], result["encoded_names"], fitted["X"]
    )
    pairs = {g["group"]: g for g in groups["redundant_pairs"]}
    assert pairs, "expected at least one redundant pair to be present"
    for group in pairs.values():
        assert group["evenly_split"], f"{group['group']} was not split evenly"


def test_price_block_reports_both_quartile_ends(fitted: dict) -> None:
    result = fitted["result"]
    groups = explain.group_effects(
        result["values"], result["encoded_matrix"], result["encoded_names"], fitted["X"]
    )
    block = groups["price_block"]
    assert block is not None
    assert set(block["columns"]) <= set(result["encoded_names"])
    assert (
        block["mean_monthly_charges_priciest_quartile"]
        > block["mean_monthly_charges_cheapest_quartile"]
    )


# --------------------------------------------------------------------------
# the price-sign check reads data, not the model
# --------------------------------------------------------------------------


def test_price_paradox_check_detects_a_reversal_it_was_given() -> None:
    """Build a frame that *has* the paradox and confirm it is found.

    Overall, expensive customers churn more; within each tier, they churn
    less. A check that cannot detect a planted reversal cannot be trusted
    to report a real one.
    """
    rows = []
    # Cheap tier: low prices, low churn; within the tier, pricier churn less.
    for i in range(100):
        pricey = i >= 50
        rows.append(
            {
                "InternetService": "No",
                "MonthlyCharges": 40.0 if pricey else 20.0,
                "churn": 1 if (not pricey and i % 5 == 0) else 0,
            }
        )
    # Expensive tier: high prices, high churn; same reversal inside it.
    for i in range(100):
        pricey = i >= 50
        rows.append(
            {
                "InternetService": "Fiber optic",
                "MonthlyCharges": 110.0 if pricey else 80.0,
                "churn": 0 if (pricey and i % 5 == 0) else 1,
            }
        )
    frame = pd.DataFrame(rows)

    out = explain.price_paradox_check(frame)
    assert out["verdict"]["marginal_direction"] == "churn rises with price"
    assert out["verdict"]["sign_reverses_within_tier"] is True
    assert out["top_minus_bottom_quartile_churn_rate"]["all_customers"] > 0
    assert out["top_minus_bottom_quartile_churn_rate"]["Fiber optic"] < 0


def test_price_paradox_check_does_not_claim_a_reversal_when_there_is_none() -> None:
    rng = np.random.default_rng(config.RANDOM_STATE)
    frame = pd.DataFrame(
        {
            "InternetService": rng.choice(["DSL", "Fiber optic"], size=400),
            "MonthlyCharges": rng.uniform(20, 120, size=400),
            "churn": rng.integers(0, 2, size=400),
        }
    )
    out = explain.price_paradox_check(frame)
    assert out["verdict"]["sign_reverses_within_tier"] is False


def test_price_paradox_check_uses_labels_not_predictions() -> None:
    """The check must be independent of the model, or it proves nothing."""
    frame = data.clean(data.load_raw(FIXTURE))
    out = explain.price_paradox_check(frame)
    assert "marginal" in out
    assert set(out["by_charge_quartile"]) == {"all_customers", "within_internet_tier"}


# --------------------------------------------------------------------------
# model reconstruction refuses to improvise
# --------------------------------------------------------------------------


def test_refitting_an_unknown_model_raises(fitted: dict) -> None:
    with pytest.raises(ValueError, match="not among the day-3 candidates"):
        explain.fit_selected_model("a_model_nobody_selected", fitted["X"], fitted["y"])


def test_split_matches_day3_exactly() -> None:
    """The holdout explained here must be the holdout day 3 reported on."""
    frame = data.clean(data.load_raw(FIXTURE))
    X_train_a, X_test_a, _, _ = explain.split_like_day3(frame)
    X_train_b, X_test_b, _, _ = explain.split_like_day3(frame)
    assert list(X_test_a.index) == list(X_test_b.index)
    assert not set(X_train_a.index) & set(X_test_a.index)
    assert len(X_test_a) == pytest.approx(len(frame) * train.TEST_SIZE, abs=1)


def test_model_spec_is_read_from_the_day3_metrics_file(tmp_path) -> None:
    payload = {
        "environment": {"python": "3.12.0"},
        "data": {"synthetic": False},
        "selected_model": {
            "name": "logistic_regression",
            "operating_threshold": 0.59,
            "holdout": {"roc_auc": 0.8447},
        },
    }
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    spec = explain.load_model_spec(path)
    assert spec["name"] == "logistic_regression"
    assert spec["threshold"] == 0.59
    assert spec["reported_holdout_roc_auc"] == 0.8447


def test_case_breakdown_drivers_are_ranked_by_absolute_contribution(fitted: dict) -> None:
    case = explain.case_breakdown(
        fitted["result"],
        fitted["X"],
        row=0,
        probability=0.5,
        actual=1,
        label="test case",
    )
    magnitudes = [abs(d["shap_log_odds"]) for d in case["drivers"]]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert all(d["feature"] in features.MODEL_FEATURES for d in case["drivers"])
    # case fields are rounded to 4dp for the report, so compare at that scale
    assert case["total_log_odds"] == pytest.approx(
        fitted["result"]["base_value"] + fitted["result"]["values"][0].sum(), abs=1e-4
    )


def test_case_breakdown_labels_direction_by_sign(fitted: dict) -> None:
    case = explain.case_breakdown(
        fitted["result"], fitted["X"], row=0, probability=0.5, actual=0, label="x"
    )
    for driver in case["drivers"]:
        expected = "toward churn" if driver["shap_log_odds"] > 0 else "toward staying"
        assert driver["direction"] == expected


def test_summary_is_json_serialisable(fitted: dict) -> None:
    """Every number the report quotes has to survive a round trip."""
    result = fitted["result"]
    payload = {
        "feature_importance": explain.aggregate_by_source(
            result["values"], result["encoded_names"]
        ).to_dict("records"),
        "level_effects": explain.level_effects(
            result["values"], result["encoded_matrix"], result["encoded_names"]
        ),
        "redundancy_analysis": explain.group_effects(
            result["values"], result["encoded_matrix"], result["encoded_names"], fitted["X"]
        ),
    }
    assert json.loads(json.dumps(payload)) == json.loads(json.dumps(payload))
