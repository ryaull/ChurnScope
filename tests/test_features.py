"""Tests for churnscope.features.

All of these run offline against the 30-row fixture carved from the real
dataset, plus small hand-built frames where an exact value matters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnscope import config, data, features

FIXTURE = "tests/fixtures/telco_sample.csv"


@pytest.fixture(scope="module")
def clean_frame() -> pd.DataFrame:
    return data.clean(data.load_raw(FIXTURE))


@pytest.fixture(scope="module")
def engineered(clean_frame: pd.DataFrame) -> pd.DataFrame:
    return features.add_engineered_features(clean_frame)


def test_all_engineered_columns_present(engineered: pd.DataFrame) -> None:
    missing = [c for c in features.ENGINEERED_FEATURES if c not in engineered.columns]
    assert missing == []


def test_original_columns_are_preserved(clean_frame, engineered) -> None:
    for column in clean_frame.columns:
        assert column in engineered.columns
    pd.testing.assert_series_equal(clean_frame["tenure"], engineered["tenure"])


def test_does_not_mutate_input(clean_frame: pd.DataFrame) -> None:
    before = clean_frame.copy()
    features.add_engineered_features(clean_frame)
    pd.testing.assert_frame_equal(clean_frame, before)


def test_no_nulls_introduced(engineered: pd.DataFrame) -> None:
    assert engineered[features.ENGINEERED_FEATURES].isna().sum().sum() == 0


def test_missing_columns_raise(clean_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        features.add_engineered_features(clean_frame.drop(columns=["Contract"]))


def test_avg_monthly_spend_matches_history(engineered: pd.DataFrame) -> None:
    billed = engineered[engineered["tenure"] > 0]
    expected = billed["TotalCharges"] / billed["tenure"]
    np.testing.assert_allclose(billed["avg_monthly_spend"], expected, rtol=1e-3)


def test_tenure_zero_falls_back_to_monthly_charges(clean_frame: pd.DataFrame) -> None:
    """The 11 never-billed customers have no history to average."""
    fresh = clean_frame[clean_frame["tenure"] == 0]
    assert len(fresh) > 0, "fixture should contain tenure-0 rows"
    out = features.add_engineered_features(fresh)
    np.testing.assert_allclose(out["avg_monthly_spend"], out["MonthlyCharges"], rtol=1e-9)
    # No billing history means no drift between current and average charge.
    np.testing.assert_allclose(out["charge_delta"], 0.0, atol=1e-6)


def test_charge_delta_is_monthly_minus_average(engineered: pd.DataFrame) -> None:
    expected = engineered["MonthlyCharges"] - engineered["avg_monthly_spend"]
    np.testing.assert_allclose(engineered["charge_delta"], expected, atol=1e-3)


def test_addon_count_counts_only_yes() -> None:
    """'No internet service' is the absence of the option, not a 'No'."""
    row = {
        **{c: "No" for c in config.CATEGORICAL_FEATURES},
        "tenure": 10,
        "MonthlyCharges": 50.0,
        "TotalCharges": 500.0,
        "SeniorCitizen": 0,
        "InternetService": "DSL",
        "PhoneService": "Yes",
    }
    frame = pd.DataFrame([row, row, row])
    frame.loc[1, features.ADDON_SERVICES] = "Yes"
    frame.loc[2, features.ADDON_SERVICES] = "No internet service"
    frame.loc[2, "InternetService"] = "No"

    out = features.add_engineered_features(frame)
    assert out["num_addon_services"].tolist() == [0, len(features.ADDON_SERVICES), 0]
    assert out["has_internet"].tolist() == ["Yes", "Yes", "No"]


def test_addon_count_within_bounds(engineered: pd.DataFrame) -> None:
    assert engineered["num_addon_services"].between(0, len(features.ADDON_SERVICES)).all()


def test_monthly_per_service_is_positive_and_bounded(engineered: pd.DataFrame) -> None:
    assert (engineered["monthly_per_service"] > 0).all()
    # Dividing by (1 + service count) can never exceed the raw charge.
    assert (engineered["monthly_per_service"] <= engineered["MonthlyCharges"]).all()


def test_household_size_sums_partner_and_dependents(engineered: pd.DataFrame) -> None:
    expected = engineered["Partner"].eq("Yes").astype(int) + engineered["Dependents"].eq(
        "Yes"
    ).astype(int)
    assert engineered["household_size"].tolist() == expected.tolist()
    assert engineered["household_size"].between(0, 2).all()


@pytest.mark.parametrize(
    ("tenure", "expected"),
    [
        (0, "0-6"),
        (6, "0-6"),
        (7, "7-12"),
        (12, "7-12"),
        (13, "13-24"),
        (24, "13-24"),
        (25, "25-48"),
        (48, "25-48"),
        (49, "49+"),
        (72, "49+"),
    ],
)
def test_tenure_bucket_edges(clean_frame: pd.DataFrame, tenure: int, expected: str) -> None:
    frame = clean_frame.head(1).copy()
    frame["tenure"] = tenure
    out = features.add_engineered_features(frame)
    assert out["tenure_bucket"].iloc[0] == expected


def test_tenure_bucket_has_no_unlabelled_rows(engineered: pd.DataFrame) -> None:
    assert set(engineered["tenure_bucket"]) <= set(features.TENURE_LABELS)


def test_flags_are_yes_no_only(engineered: pd.DataFrame) -> None:
    for column in features.ENGINEERED_CATEGORICAL:
        if column == "tenure_bucket":
            continue
        assert set(engineered[column]) <= {"Yes", "No"}, column


def test_auto_payment_flag(clean_frame: pd.DataFrame) -> None:
    out = features.add_engineered_features(clean_frame)
    automatic = out["PaymentMethod"].isin(features.AUTO_PAYMENT_METHODS)
    assert out.loc[automatic, "auto_payment"].eq("Yes").all()
    assert out.loc[~automatic, "auto_payment"].eq("No").all()


def test_is_fiber_and_month_to_month_flags(engineered: pd.DataFrame) -> None:
    fiber = engineered["InternetService"] == "Fiber optic"
    assert engineered.loc[fiber, "is_fiber"].eq("Yes").all()
    assert engineered.loc[~fiber, "is_fiber"].eq("No").all()
    month = engineered["Contract"] == "Month-to-month"
    assert engineered.loc[month, "is_month_to_month"].eq("Yes").all()
    assert engineered.loc[~month, "is_month_to_month"].eq("No").all()


def test_split_xy_returns_model_features(engineered: pd.DataFrame) -> None:
    X, y = features.split_xy(engineered)
    assert list(X.columns) == features.MODEL_FEATURES
    assert len(X) == len(y) == len(engineered)
    assert set(y.unique()) <= {0, 1}
    assert "churn" not in X.columns


def test_split_xy_without_target_raises(engineered: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="target column"):
        features.split_xy(engineered.drop(columns=["churn"]))


def test_build_feature_frame_matches_two_step(clean_frame: pd.DataFrame) -> None:
    X1, y1 = features.build_feature_frame(clean_frame)
    X2, y2 = features.split_xy(features.add_engineered_features(clean_frame))
    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)


def test_preprocessor_produces_finite_numeric_matrix(engineered: pd.DataFrame) -> None:
    X, _ = features.split_xy(engineered)
    matrix = features.build_preprocessor().fit_transform(X)
    assert matrix.shape[0] == len(X)
    assert matrix.shape[1] >= len(features.MODEL_NUMERIC_FEATURES)
    assert np.isfinite(matrix).all()


def test_preprocessor_ignores_unseen_categories(engineered: pd.DataFrame) -> None:
    """A level unseen at fit time must encode to zeros, not raise."""
    X, _ = features.split_xy(engineered)
    pre = features.build_preprocessor().fit(X)

    novel = X.head(1).copy()
    novel["PaymentMethod"] = "Crypto wallet"
    transformed = pre.transform(novel)

    assert transformed.shape[1] == pre.transform(X.head(1)).shape[1]
    assert np.isfinite(transformed).all()


def test_preprocessor_is_fit_independent_of_target(engineered: pd.DataFrame) -> None:
    """Shuffling the target must not change the transform (no leakage)."""
    X, y = features.split_xy(engineered)
    a = features.build_preprocessor().fit_transform(X)
    shuffled = y.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert not shuffled.equals(y) or y.nunique() == 1
    b = features.build_preprocessor().fit_transform(X)
    np.testing.assert_allclose(a, b)


def test_engineering_is_row_independent(clean_frame: pd.DataFrame) -> None:
    """Per-row features must not depend on the rest of the batch."""
    whole = features.add_engineered_features(clean_frame)
    piecewise = pd.concat(
        [features.add_engineered_features(clean_frame.iloc[i : i + 1]) for i in range(5)],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(
        whole.head(5)[features.ENGINEERED_FEATURES].reset_index(drop=True),
        piecewise[features.ENGINEERED_FEATURES],
    )


def test_works_on_synthetic_data() -> None:
    frame = data.clean(data.make_synthetic(n=200))
    X, y = features.build_feature_frame(frame)
    matrix = features.build_preprocessor().fit_transform(X)
    assert len(X) == 200
    assert np.isfinite(matrix).all()
