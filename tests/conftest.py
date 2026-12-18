"""Shared fixtures.

The serving tests need a real, loadable model artifact. Rather than mock the
pipeline — which would let a genuine train/serve break pass — they train a
small logistic regression on the tracked 30-row fixture and dump it in
exactly the shape ``python -m churnscope.train`` writes. It is a real sklearn
pipeline with the real preprocessor, so the whole feature path is exercised.

What it is *not* is a model with meaningful performance: 30 rows cannot
support a claim about anything. No test here asserts a probability value, an
accuracy, or any other quality figure — only mechanics (shape, determinism,
provenance, error handling). The numbers that mean something live in
``reports/metrics.json``, produced on the full dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sklearn.linear_model import LogisticRegression

from churnscope import config, data, features, serving, train

FIXTURE_CSV = Path("tests/fixtures/telco_sample.csv")


@pytest.fixture(scope="session")
def fixture_frame():
    """The tracked sample, cleaned — the same input training would see."""
    return data.clean(data.load_raw(FIXTURE_CSV))


@pytest.fixture(scope="session")
def fixture_records(fixture_frame):
    """Fixture rows as API-shaped records: raw features, no target."""
    return fixture_frame[config.FEATURES].to_dict("records")


@pytest.fixture(scope="session")
def model_artifact(tmp_path_factory, fixture_frame) -> Path:
    """Train a real (tiny) model and dump it in the production artifact shape."""
    import joblib

    X, y = features.build_feature_frame(fixture_frame)
    pipeline = train.make_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0)
    )
    pipeline.fit(X, y)

    path = tmp_path_factory.mktemp("model") / train.MODEL_FILENAME
    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": 0.55,
            "model_name": "logistic_regression",
            "features": features.MODEL_FEATURES,
            "trained_at": "2026-01-01T00:00:00+00:00",
        },
        path,
    )
    return path


@pytest.fixture(scope="session")
def bundle(model_artifact) -> serving.ModelBundle:
    return serving.load_bundle(model_artifact)


@pytest.fixture
def served_app(monkeypatch, model_artifact):
    """A TestClient wired to the fixture model, with app state isolated.

    The app loads its model in the lifespan handler, so the environment
    override has to be in place before the client context is entered.
    """
    from fastapi.testclient import TestClient

    from churnscope import api

    monkeypatch.setenv(serving.MODEL_PATH_ENV, str(model_artifact))
    saved = dict(api.STATE)
    with TestClient(api.app) as client:
        yield client
    api.STATE.update(saved)


@pytest.fixture
def unserved_app(monkeypatch, tmp_path):
    """A TestClient whose configured model path does not exist."""
    from fastapi.testclient import TestClient

    from churnscope import api

    monkeypatch.setenv(serving.MODEL_PATH_ENV, str(tmp_path / "absent.joblib"))
    saved = dict(api.STATE)
    with TestClient(api.app) as client:
        yield client
    api.STATE.update(saved)


@pytest.fixture
def metrics_file(tmp_path, monkeypatch) -> Path:
    """A metrics.json in the shape churnscope.train writes."""
    payload = {
        "data": {"holdout_rows": 1409, "synthetic": False},
        "selected_model": {
            "name": "logistic_regression",
            "operating_threshold": 0.59,
            "holdout": {
                "roc_auc": 0.8447,
                "pr_auc": 0.6506,
                "at_selected_threshold": {
                    "precision": 0.5544,
                    "recall": 0.7219,
                    "f1": 0.6271,
                },
            },
        },
    }
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
