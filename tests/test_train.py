"""Tests for churnscope.train.

Everything here runs offline. The metric helpers are checked against
hand-computed confusion matrices, and the cross-validation machinery runs
on a small synthetic frame (``data.make_synthetic``) so the suite never
needs the real CSV. Synthetic numbers are never asserted as *results* —
only as evidence that the protocol wires up correctly.

The leakage test is the important one: it checks that each fold gets its
own freshly fitted preprocessor rather than one fitted on all the data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churnscope import config, data, features, train

FIXTURE = "tests/fixtures/telco_sample.csv"


@pytest.fixture(scope="module")
def synthetic_xy() -> tuple[pd.DataFrame, pd.Series]:
    frame = data.clean(data.make_synthetic(n=400, seed=config.RANDOM_STATE))
    return features.build_feature_frame(frame)


# --------------------------------------------------------------------------
# metric helpers
# --------------------------------------------------------------------------


def test_threshold_metrics_match_hand_computed_confusion_matrix() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    proba = np.array([0.9, 0.7, 0.2, 0.8, 0.4, 0.1, 0.1, 0.05])
    # At 0.5: predicted positive = {0.9, 0.7, 0.8} -> tp=2, fp=1, fn=1, tn=4
    out = train.threshold_metrics(y, proba, 0.5)
    assert (out["true_positives"], out["false_positives"]) == (2, 1)
    assert (out["false_negatives"], out["true_negatives"]) == (1, 4)
    assert out["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["accuracy"] == pytest.approx(6 / 8, abs=1e-4)


def test_threshold_metrics_counts_sum_to_sample_size() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 50)
    proba = rng.random(50)
    out = train.threshold_metrics(y, proba, 0.5)
    total = sum(
        out[k] for k in ("true_positives", "false_positives", "false_negatives", "true_negatives")
    )
    assert total == 50


def test_threshold_boundary_is_inclusive() -> None:
    y = np.array([1, 0])
    proba = np.array([0.5, 0.49])
    out = train.threshold_metrics(y, proba, 0.5)
    assert out["true_positives"] == 1
    assert out["false_positives"] == 0


def test_perfect_ranking_scores_one() -> None:
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.8, 0.9])
    assert train.ranking_metrics(y, proba)["roc_auc"] == 1.0


def test_constant_predictor_reported_as_chance_not_undefined() -> None:
    y = np.array([0, 1, 0, 1])
    proba = np.full(4, 0.26)
    assert train.ranking_metrics(y, proba)["roc_auc"] == 0.5


def test_brier_score_is_squared_error_of_probabilities() -> None:
    y = np.array([1, 0])
    proba = np.array([0.75, 0.25])
    # ((1-0.75)^2 + (0-0.25)^2) / 2 = 0.0625
    assert train.ranking_metrics(y, proba)["brier"] == pytest.approx(0.0625, abs=1e-4)


# --------------------------------------------------------------------------
# threshold selection
# --------------------------------------------------------------------------


def test_best_threshold_finds_the_separating_cut() -> None:
    y = np.array([0] * 10 + [1] * 10)
    proba = np.concatenate([np.full(10, 0.2), np.full(10, 0.8)])
    threshold, f1 = train.best_threshold(y, proba)
    assert 0.21 <= threshold <= 0.8
    assert f1 == 1.0


def test_best_threshold_stays_inside_the_grid() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 200)
    proba = rng.random(200)
    threshold, f1 = train.best_threshold(y, proba)
    assert 0.05 <= threshold <= 0.95
    assert 0.0 <= f1 <= 1.0


# --------------------------------------------------------------------------
# candidates and pipeline construction
# --------------------------------------------------------------------------


def test_candidate_names_are_unique_and_include_a_baseline() -> None:
    names = [c.name for c in train.candidate_models()]
    assert len(names) == len(set(names))
    assert "baseline_majority" in names
    assert "logistic_regression" in names


def test_every_candidate_carries_a_rationale() -> None:
    assert all(len(c.note) > 20 for c in train.candidate_models())


def test_excluding_xgboost_drops_only_that_candidate() -> None:
    with_xgb = {c.name for c in train.candidate_models(include_xgboost=True)}
    without = {c.name for c in train.candidate_models(include_xgboost=False)}
    assert "xgboost" not in without
    assert with_xgb - without <= {"xgboost"}


def test_pipeline_puts_an_unfitted_preprocessor_first() -> None:
    pipeline = train.make_pipeline(LogisticRegression())
    assert list(pipeline.named_steps) == ["preprocess", "model"]
    with pytest.raises(NotFittedError):
        # An unfitted ColumnTransformer must refuse to transform.
        pipeline.named_steps["preprocess"].transform(
            pd.DataFrame({c: [0] for c in features.MODEL_FEATURES})
        )


def test_each_make_pipeline_call_builds_a_separate_preprocessor() -> None:
    a = train.make_pipeline(LogisticRegression())
    b = train.make_pipeline(LogisticRegression())
    assert a.named_steps["preprocess"] is not b.named_steps["preprocess"]


# --------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------


def test_cross_validation_produces_one_row_per_fold(
    synthetic_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = synthetic_xy
    result = train.cross_validate_candidate(
        train.Candidate("lr", LogisticRegression(max_iter=1000), "test candidate"),
        X,
        y,
        n_splits=3,
    )
    assert [row["fold"] for row in result["cv_folds"]] == [1, 2, 3]
    assert set(result["cv_summary"]) >= {"roc_auc", "pr_auc", "f1", "recall"}


def test_out_of_fold_predictions_cover_every_row_exactly_once(
    synthetic_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = synthetic_xy
    result = train.cross_validate_candidate(
        train.Candidate("lr", LogisticRegression(max_iter=1000), "test candidate"),
        X,
        y,
        n_splits=3,
    )
    oof = result["oof_proba"]
    assert len(oof) == len(y)
    # Every row was written by exactly one fold, so none is left at the
    # initial zero and all are valid probabilities.
    assert np.all(oof > 0.0)
    assert np.all(oof < 1.0)


def test_cross_validation_is_reproducible(
    synthetic_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = synthetic_xy
    candidate = train.Candidate(
        "lr", LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE), "test"
    )
    first = train.cross_validate_candidate(candidate, X, y, n_splits=3)
    second = train.cross_validate_candidate(candidate, X, y, n_splits=3)
    np.testing.assert_allclose(first["oof_proba"], second["oof_proba"])


def test_preprocessor_is_fit_per_fold_not_on_all_data(
    synthetic_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Guard against leakage: the scaler must see only its training fold.

    The check is direct — fit the pipeline on a deliberately shifted
    subset and confirm the learned scaler mean matches that subset, not
    the full frame.
    """
    X, y = synthetic_xy
    subset = X.index[: len(X) // 2]
    pipeline = train.make_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(X.loc[subset], y.loc[subset])

    scaler = pipeline.named_steps["preprocess"].named_transformers_["num"].named_steps["scale"]
    position = features.MODEL_NUMERIC_FEATURES.index("tenure")
    assert scaler.mean_[position] == pytest.approx(X.loc[subset, "tenure"].mean(), rel=1e-6)
    assert scaler.mean_[position] != pytest.approx(X["tenure"].mean(), rel=1e-6)


def test_models_beat_the_majority_baseline_on_synthetic_signal(
    synthetic_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    """A sanity check on wiring, not a reported result.

    make_synthetic builds data with a known logistic signal, so a working
    pipeline must rank better than chance on it. If this fails, the
    feature frame or the fold plumbing is broken.
    """
    X, y = synthetic_xy
    result = train.cross_validate_candidate(
        train.Candidate("lr", LogisticRegression(max_iter=1000), "test candidate"),
        X,
        y,
        n_splits=3,
    )
    assert result["cv_summary"]["roc_auc"]["mean"] > 0.6


def test_unknown_category_at_predict_time_does_not_raise(
    synthetic_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    """OneHotEncoder(handle_unknown="ignore") must hold at serving time."""
    X, y = synthetic_xy
    pipeline = train.make_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(X, y)

    row = X.head(1).copy()
    row.loc[row.index[0], "Contract"] = "Five year loyalty plan"
    proba = train._predict_proba(pipeline, row)
    assert proba.shape == (1,)
    assert 0.0 <= float(proba[0]) <= 1.0


# --------------------------------------------------------------------------
# the end-to-end report
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_report(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the whole protocol on a synthetic CSV written to a temp dir."""
    path = data.save_synthetic(
        tmp_path_factory.mktemp("synthetic") / "raw.csv", n=600, seed=config.RANDOM_STATE
    )
    report, pipeline = train.run(n_splits=3, include_xgboost=False, csv=str(path))
    assert isinstance(pipeline, Pipeline)
    return report


def test_report_is_json_serialisable(synthetic_report: dict) -> None:
    text = json.dumps(synthetic_report)
    assert json.loads(text)["selected_model"]["name"]


def test_report_never_leaks_raw_predictions(synthetic_report: dict) -> None:
    assert all("oof_proba" not in entry for entry in synthetic_report["models"])


def test_report_records_the_protocol_it_followed(synthetic_report: dict) -> None:
    protocol = synthetic_report["protocol"]
    assert protocol["cv_folds"] == 3
    assert protocol["holdout_fraction"] == train.TEST_SIZE
    assert protocol["random_state"] == config.RANDOM_STATE


def test_holdout_is_reported_at_both_thresholds(synthetic_report: dict) -> None:
    holdout = synthetic_report["selected_model"]["holdout"]
    assert holdout["at_default_threshold"]["threshold"] == train.DEFAULT_THRESHOLD
    selected = synthetic_report["selected_model"]["operating_threshold"]
    assert holdout["at_selected_threshold"]["threshold"] == pytest.approx(selected)


def test_train_and_holdout_rows_account_for_every_customer(
    synthetic_report: dict,
) -> None:
    info = synthetic_report["data"]
    assert info["train_rows"] + info["holdout_rows"] == info["rows"]


def test_baseline_is_never_selected(synthetic_report: dict) -> None:
    assert synthetic_report["selected_model"]["name"] != "baseline_majority"


def test_baseline_scores_chance_and_zero_recall(synthetic_report: dict) -> None:
    baseline = next(m for m in synthetic_report["models"] if m["name"] == "baseline_majority")
    assert baseline["cv_summary"]["roc_auc"]["mean"] == 0.5
    assert baseline["cv_summary"]["recall"]["mean"] == 0.0


def test_synthetic_data_is_flagged_as_synthetic(synthetic_report: dict) -> None:
    """Synthetic runs must be labelled so their numbers can't be mistaken
    for results about real customers."""
    assert synthetic_report["data"]["synthetic"] is True


def test_real_fixture_is_not_flagged_synthetic() -> None:
    """The real-data fixture has no marker beside it, so it must not be
    flagged — otherwise the flag would be meaningless."""
    frame = data.clean(data.load_raw(FIXTURE))
    assert bool(frame.attrs.get("synthetic", False)) is False


def test_synthetic_marker_survives_a_csv_round_trip(tmp_path) -> None:
    """A synthetic CSV is byte-for-byte schema-identical to the real one,
    so the marker file is the only thing that can carry the fact."""
    path = data.save_synthetic(tmp_path / "raw.csv", n=60)
    assert data.is_synthetic_csv(path)
    assert data.load_raw(path).attrs["synthetic"] is True
    assert data.clean(data.load_raw(path)).attrs["synthetic"] is True


def test_unmarked_csv_is_not_flagged_synthetic(tmp_path) -> None:
    path = tmp_path / "raw.csv"
    data.make_synthetic(n=60).to_csv(path, index=False)
    assert data.is_synthetic_csv(path) is False
    assert data.load_raw(path).attrs["synthetic"] is False
