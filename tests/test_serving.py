"""Tests for churnscope.serving — the framework-agnostic inference layer.

The headline test is ``test_serving_matches_training_feature_path``. Every
other guarantee in this file is secondary to it: if the engineered frame the
API builds ever stops being identical to the one training built, the model is
being asked questions in a language it was not fit in, and every probability
it returns is quietly wrong while every route test still passes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnscope import config, data, features, serving

# --------------------------------------------------------------------------
# the skew guarantee
# --------------------------------------------------------------------------


def test_serving_matches_training_feature_path(fixture_frame) -> None:
    """The serving feature frame is identical to the training one.

    Both paths start from the same raw CSV. Training goes through
    ``data.clean`` -> ``features.add_engineered_features``; serving goes
    through ``serving.to_feature_frame`` from dict records. The frames must
    agree on columns, order, values and dtypes — ``check_dtype=True`` matters,
    because an int64 column arriving as float64 changes nothing visible here
    and everything downstream of the scaler.
    """
    training = features.add_engineered_features(fixture_frame)[features.MODEL_FEATURES]
    records = fixture_frame[config.FEATURES].to_dict("records")
    served = serving.to_feature_frame(records)

    pd.testing.assert_frame_equal(served, training, check_dtype=True)


def test_blank_total_charges_survives_the_round_trip(fixture_frame) -> None:
    """The fixture's tenure-0 rows reach the model as training sees them.

    The fixture deliberately contains two of the dataset's 11 blank
    ``TotalCharges`` rows. Training fills them with 0.0; serving must too,
    and must agree on the ``avg_monthly_spend`` derived from them.
    """
    zero_tenure = fixture_frame[fixture_frame["tenure"] == 0]
    assert len(zero_tenure) >= 1, "fixture should retain at least one not-yet-billed customer"

    records = zero_tenure[config.FEATURES].to_dict("records")
    for record in records:
        record["TotalCharges"] = " "  # how the published CSV encodes it

    served = serving.to_feature_frame(records)
    training = features.add_engineered_features(zero_tenure)[features.MODEL_FEATURES]
    pd.testing.assert_frame_equal(
        served.reset_index(drop=True), training.reset_index(drop=True), check_dtype=True
    )


# --------------------------------------------------------------------------
# record validation
# --------------------------------------------------------------------------


def test_missing_field_names_the_field(fixture_records) -> None:
    record = dict(fixture_records[0])
    del record["Contract"]
    with pytest.raises(serving.InvalidRecordError, match="Contract"):
        serving.to_feature_frame([record])


@pytest.mark.parametrize("blank", [None, float("nan"), "", "   "])
def test_blank_total_charges_rejected_when_tenure_is_nonzero(fixture_records, blank) -> None:
    """Every shape of "not supplied" is caught, not just None.

    The whitespace case is the one that matters: it is how the real CSV
    encodes a blank, and an earlier draft let it slip past the tenure-0
    exemption into ``pd.to_numeric``.
    """
    record = dict(fixture_records[0])
    record["tenure"] = 24
    record["TotalCharges"] = blank
    with pytest.raises(serving.InvalidRecordError, match="TotalCharges is required"):
        serving.to_feature_frame([record])


def test_blank_total_charges_allowed_when_tenure_is_zero(fixture_records) -> None:
    record = dict(fixture_records[0])
    record["tenure"] = 0
    record["TotalCharges"] = None
    frame = serving.to_raw_frame([record])
    assert frame.loc[0, "TotalCharges"] == 0.0


def test_non_numeric_value_is_rejected_by_name(fixture_records) -> None:
    record = dict(fixture_records[0])
    record["MonthlyCharges"] = "not a number"
    with pytest.raises(serving.InvalidRecordError, match="MonthlyCharges"):
        serving.to_feature_frame([record])


def test_empty_batch_is_rejected() -> None:
    with pytest.raises(serving.InvalidRecordError, match="no records"):
        serving.to_feature_frame([])


def test_oversized_batch_is_rejected(fixture_records) -> None:
    records = [dict(fixture_records[0])] * (serving.MAX_BATCH_SIZE + 1)
    with pytest.raises(serving.InvalidRecordError, match="batch limit"):
        serving.to_raw_frame(records)


def test_unknown_categorical_level_reaches_the_encoder_as_zeros(bundle, fixture_records) -> None:
    """serving does not police levels — the schema does, and the encoder absorbs.

    This documents the division of labour: ``handle_unknown="ignore"`` means an
    unrecognised level cannot crash the model, which is why the API layer has
    to reject it up front rather than relying on an exception that never comes.
    """
    record = dict(fixture_records[0])
    record["Contract"] = "Fortnightly"  # not a level the encoder ever saw
    proba = serving.predict_proba(bundle, [record])
    assert proba.shape == (1,)
    assert 0.0 <= float(proba[0]) <= 1.0


# --------------------------------------------------------------------------
# artifact loading
# --------------------------------------------------------------------------


def test_missing_artifact_raises_with_the_fix(tmp_path) -> None:
    with pytest.raises(serving.ModelUnavailableError, match="churnscope.train"):
        serving.load_bundle(tmp_path / "nope.joblib")


def test_artifact_of_the_wrong_shape_is_rejected(tmp_path) -> None:
    import joblib

    path = tmp_path / "wrong.joblib"
    joblib.dump({"not_a_pipeline": 1}, path)
    with pytest.raises(serving.ModelUnavailableError, match="not a ChurnScope artifact"):
        serving.load_bundle(path)


def test_artifact_missing_threshold_is_rejected(tmp_path, bundle) -> None:
    import joblib

    path = tmp_path / "partial.joblib"
    joblib.dump({"pipeline": bundle.pipeline, "model_name": "logistic_regression"}, path)
    with pytest.raises(serving.ModelUnavailableError, match="threshold"):
        serving.load_bundle(path)


def test_bundle_carries_its_threshold_and_provenance(bundle) -> None:
    assert bundle.model_name == "logistic_regression"
    assert 0.0 < bundle.threshold < 1.0
    assert bundle.trained_at
    assert bundle.feature_names == features.MODEL_FEATURES


def test_model_path_honours_the_environment_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(serving.MODEL_PATH_ENV, str(tmp_path / "custom.joblib"))
    assert serving.model_path() == tmp_path / "custom.joblib"
    monkeypatch.delenv(serving.MODEL_PATH_ENV)
    assert serving.model_path().name == "churn_model.joblib"


def test_load_metrics_returns_none_when_absent(tmp_path) -> None:
    assert serving.load_metrics(tmp_path / "metrics.json") is None


def test_load_metrics_reads_the_file(metrics_file) -> None:
    payload = serving.load_metrics(metrics_file)
    assert payload["selected_model"]["name"] == "logistic_regression"


# --------------------------------------------------------------------------
# prediction mechanics
# --------------------------------------------------------------------------


def test_predict_returns_one_result_per_record(bundle, fixture_records) -> None:
    results = serving.predict(bundle, fixture_records)
    assert len(results) == len(fixture_records)
    for result in results:
        assert 0.0 <= result["churn_probability"] <= 1.0
        assert result["will_churn"] == (result["churn_probability"] >= result["threshold"])


def test_predict_is_deterministic(bundle, fixture_records) -> None:
    first = serving.predict(bundle, fixture_records)
    second = serving.predict(bundle, fixture_records)
    assert first == second


def test_batch_scoring_equals_one_by_one(bundle, fixture_records) -> None:
    """A batch is a vectorised pass, not a different computation.

    Row ordering inside a batch must not change any individual answer — the
    scaler is already fitted, so nothing about one row may influence another.
    """
    batched = serving.predict_proba(bundle, fixture_records)
    singly = np.array([serving.predict_proba(bundle, [r])[0] for r in fixture_records])
    np.testing.assert_allclose(batched, singly, rtol=0, atol=1e-12)


def test_threshold_override_changes_the_flag_not_the_probability(bundle, fixture_records) -> None:
    default = serving.predict(bundle, fixture_records)
    lenient = serving.predict(bundle, fixture_records, threshold=0.05)
    strict = serving.predict(bundle, fixture_records, threshold=0.95)

    assert [r["churn_probability"] for r in default] == [r["churn_probability"] for r in lenient]
    assert sum(r["will_churn"] for r in lenient) >= sum(r["will_churn"] for r in default)
    assert sum(r["will_churn"] for r in strict) <= sum(r["will_churn"] for r in default)
    assert all(r["threshold"] == 0.05 for r in lenient)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.5])
def test_out_of_range_threshold_is_rejected(bundle, fixture_records, bad) -> None:
    with pytest.raises(serving.InvalidRecordError, match="threshold must lie"):
        serving.predict(bundle, [fixture_records[0]], threshold=bad)


def test_customer_id_is_echoed_and_not_a_feature(bundle, fixture_records) -> None:
    record = dict(fixture_records[0])
    record[config.ID_COLUMN] = "TEST-0001"
    results = serving.predict(bundle, [record])
    assert results[0]["customer_id"] == "TEST-0001"
    assert config.ID_COLUMN not in serving.to_feature_frame([record]).columns


def test_customer_id_does_not_affect_the_probability(bundle, fixture_records) -> None:
    plain = dict(fixture_records[0])
    labelled = {**plain, config.ID_COLUMN: "SOME-ID"}
    assert (
        serving.predict(bundle, [plain])[0]["churn_probability"]
        == serving.predict(bundle, [labelled])[0]["churn_probability"]
    )


# --------------------------------------------------------------------------
# risk bands
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.00, "low"),
        (0.24, "low"),
        (0.25, "medium"),
        (0.49, "medium"),
        (0.50, "high"),
        (0.74, "high"),
        (0.75, "critical"),
        (1.00, "critical"),
    ],
)
def test_risk_bands_at_a_threshold_of_half(probability, expected) -> None:
    assert serving.risk_band(probability, 0.5) == expected


def test_risk_bands_follow_the_threshold(fixture_records) -> None:
    """The bands are anchored to the cut, not to fixed numbers.

    A probability of 0.45 is "medium" under a 0.5 cut and "high" under a 0.4
    one; that is the intended behaviour, and it is why the band is reported
    next to the threshold that produced it.
    """
    assert serving.risk_band(0.45, 0.5) == "medium"
    assert serving.risk_band(0.45, 0.4) == "high"


def test_every_band_is_reachable() -> None:
    bands = {serving.risk_band(p / 100, 0.59) for p in range(0, 101)}
    assert bands == {"low", "medium", "high", "critical"}


# --------------------------------------------------------------------------
# the declared level contract
# --------------------------------------------------------------------------


def test_declared_levels_cover_exactly_the_categorical_features() -> None:
    assert set(config.CATEGORICAL_LEVELS) == set(config.CATEGORICAL_FEATURES)


def test_fixture_values_are_all_declared_levels(fixture_frame) -> None:
    """Upstream drift in the dataset fails here, not in production.

    If the published CSV ever gains a new level, the tracked fixture is
    regenerated from it and this test fails — which is the point. A new level
    reaching serving would be silently one-hot-encoded as all zeros.
    """
    for column, levels in config.CATEGORICAL_LEVELS.items():
        unexpected = sorted(set(fixture_frame[column]) - set(levels))
        assert not unexpected, f"{column} has undeclared levels: {unexpected}"


def test_synthetic_generator_respects_the_declared_levels() -> None:
    """The fallback generator must produce scoreable records too."""
    frame = data.clean(data.make_synthetic(n=300, seed=config.RANDOM_STATE))
    for column, levels in config.CATEGORICAL_LEVELS.items():
        unexpected = sorted(set(frame[column]) - set(levels))
        assert not unexpected, f"synthetic {column} has undeclared levels: {unexpected}"
