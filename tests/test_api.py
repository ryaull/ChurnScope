"""Integration tests for the ChurnScope FastAPI app.

These drive the real application through ``TestClient`` (httpx under the
hood) against a real model trained on the tracked fixture — no mocked
pipeline, no network. What they check is HTTP behaviour: status codes,
response shape, validation at the edge, and the two states a serving process
can be in (model loaded, model absent).

No test here asserts a probability value. The fixture model is trained on 30
rows and its outputs mean nothing; asserting one would be inventing a result.
"""

from __future__ import annotations

import pytest

from churnscope import api, config, serving


def _example() -> dict:
    from churnscope.schemas import CustomerRecord

    return dict(CustomerRecord.model_config["json_schema_extra"]["example"])


# --------------------------------------------------------------------------
# ops endpoints
# --------------------------------------------------------------------------


def test_health_is_ok_with_a_model(served_app) -> None:
    response = served_app.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_health_is_still_ok_without_a_model(unserved_app) -> None:
    """Liveness must not depend on the model.

    A fresh clone has no artifact (it is git-ignored), and a process that
    reports itself unhealthy there would be restarted forever by an
    orchestrator for a condition no restart can fix.
    """
    response = unserved_app.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


def test_ready_is_200_with_a_model(served_app) -> None:
    response = served_app.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_ready_is_503_without_a_model_and_says_why(unserved_app) -> None:
    response = unserved_app.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert "churnscope.train" in body["detail"]


# --------------------------------------------------------------------------
# /model
# --------------------------------------------------------------------------


def test_model_info_describes_what_is_served(served_app) -> None:
    body = served_app.get("/model").json()
    assert body["model_name"] == "logistic_regression"
    assert 0.0 < body["operating_threshold"] < 1.0
    assert body["n_model_features"] == 30
    assert body["n_raw_features"] == 19
    assert "not statistically distinguishable" in body["selection_note"]


def test_model_info_is_503_without_a_model(unserved_app) -> None:
    response = unserved_app.get("/model")
    assert response.status_code == 503
    assert "churnscope.train" in response.json()["detail"]


def test_holdout_summary_is_read_from_metrics_not_hardcoded(metrics_file) -> None:
    """Performance figures come out of metrics.json, never out of code."""
    metrics = serving.load_metrics(metrics_file)
    summary = api._holdout_summary(metrics)
    assert summary.rows == 1409
    assert summary.roc_auc == 0.8447
    assert summary.recall_at_threshold == 0.7219


def test_holdout_summary_is_none_when_metrics_are_absent() -> None:
    assert api._holdout_summary(None) is None


def test_holdout_summary_is_none_when_metrics_are_malformed() -> None:
    """A metrics file of the wrong shape means silence, not a guessed number."""
    assert api._holdout_summary({"selected_model": {}}) is None


# --------------------------------------------------------------------------
# /predict
# --------------------------------------------------------------------------


def test_predict_scores_one_customer(served_app) -> None:
    response = served_app.post("/predict", json={"customer": _example()})
    assert response.status_code == 200
    body = response.json()
    prediction = body["prediction"]
    assert prediction["customer_id"] == "7590-VHVEG"
    assert 0.0 <= prediction["churn_probability"] <= 1.0
    assert prediction["will_churn"] == (prediction["churn_probability"] >= prediction["threshold"])
    assert prediction["risk_band"] in {"low", "medium", "high", "critical"}
    assert body["model_name"] == "logistic_regression"
    assert body["model_trained_at"]


def test_predict_echoes_the_threshold_it_applied(served_app) -> None:
    """A probability without its operating point is not actionable."""
    default = served_app.post("/predict", json={"customer": _example()}).json()
    override = served_app.post("/predict", json={"customer": _example(), "threshold": 0.2}).json()

    assert override["prediction"]["threshold"] == 0.2
    assert default["prediction"]["threshold"] != 0.2
    assert override["prediction"]["churn_probability"] == default["prediction"]["churn_probability"]


def test_predict_without_a_customer_id_returns_null(served_app) -> None:
    payload = _example()
    del payload["customerID"]
    body = served_app.post("/predict", json={"customer": payload}).json()
    assert body["prediction"]["customer_id"] is None


def test_predict_is_503_without_a_model(unserved_app) -> None:
    response = unserved_app.post("/predict", json={"customer": _example()})
    assert response.status_code == 503


# --------------------------------------------------------------------------
# validation at the edge
# --------------------------------------------------------------------------


def test_unknown_categorical_level_is_422_naming_the_field(served_app) -> None:
    """The schema rejects what the encoder would have silently absorbed."""
    payload = _example()
    payload["InternetService"] = "Fiber Optic"  # real level, wrong case
    response = served_app.post("/predict", json={"customer": payload})
    assert response.status_code == 422
    assert any("InternetService" in str(err["loc"]) for err in response.json()["detail"])


def test_unknown_field_is_rejected(served_app) -> None:
    payload = _example()
    payload["monthly_charges"] = 50.0  # snake-case lookalike
    response = served_app.post("/predict", json={"customer": payload})
    assert response.status_code == 422


def test_missing_required_field_is_422(served_app) -> None:
    payload = _example()
    del payload["Contract"]
    response = served_app.post("/predict", json={"customer": payload})
    assert response.status_code == 422
    assert any("Contract" in str(err["loc"]) for err in response.json()["detail"])


def test_missing_total_charges_on_a_tenured_customer_is_422(served_app) -> None:
    payload = _example()
    payload["tenure"] = 24
    payload["TotalCharges"] = None
    response = served_app.post("/predict", json={"customer": payload})
    assert response.status_code == 422
    assert "TotalCharges is required" in response.text


def test_missing_total_charges_on_a_new_customer_is_accepted(served_app) -> None:
    payload = _example()
    payload["tenure"] = 0
    payload["TotalCharges"] = None
    response = served_app.post("/predict", json={"customer": payload})
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenure", -1),
        ("tenure", 500),
        ("MonthlyCharges", -5.0),
        ("SeniorCitizen", 2),
        ("TotalCharges", -1.0),
    ],
)
def test_out_of_range_values_are_422(served_app, field, value) -> None:
    payload = _example()
    payload[field] = value
    assert served_app.post("/predict", json={"customer": payload}).status_code == 422


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.2])
def test_out_of_range_threshold_is_422(served_app, threshold) -> None:
    response = served_app.post("/predict", json={"customer": _example(), "threshold": threshold})
    assert response.status_code == 422


# --------------------------------------------------------------------------
# /predict/batch
# --------------------------------------------------------------------------


def test_batch_scores_every_customer(served_app, fixture_records) -> None:
    customers = [
        {k: v for k, v in record.items() if k in config.FEATURES} for record in fixture_records
    ]
    response = served_app.post("/predict/batch", json={"customers": customers})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == len(customers)
    assert len(body["predictions"]) == len(customers)
    assert body["flagged"] == sum(p["will_churn"] for p in body["predictions"])


def test_batch_agrees_with_single_predictions(served_app, fixture_records) -> None:
    """Going through the batch route must not change an individual answer."""
    customers = [
        {k: v for k, v in record.items() if k in config.FEATURES} for record in fixture_records[:5]
    ]
    batch = served_app.post("/predict/batch", json={"customers": customers}).json()
    for customer, prediction in zip(customers, batch["predictions"], strict=True):
        single = served_app.post("/predict", json={"customer": customer}).json()
        assert single["prediction"]["churn_probability"] == prediction["churn_probability"]


def test_empty_batch_is_422(served_app) -> None:
    assert served_app.post("/predict/batch", json={"customers": []}).status_code == 422


def test_oversized_batch_is_422(served_app) -> None:
    customers = [_example()] * (serving.MAX_BATCH_SIZE + 1)
    response = served_app.post("/predict/batch", json={"customers": customers})
    assert response.status_code == 422


def test_one_bad_record_rejects_the_whole_batch(served_app) -> None:
    """Partial success would leave a caller guessing which rows were scored."""
    good = _example()
    bad = _example()
    bad["Contract"] = "Fortnightly"
    response = served_app.post("/predict/batch", json={"customers": [good, bad]})
    assert response.status_code == 422
    assert any("1" in str(err["loc"]) for err in response.json()["detail"])


def test_batch_threshold_override_applies_to_every_prediction(served_app) -> None:
    body = served_app.post(
        "/predict/batch", json={"customers": [_example(), _example()], "threshold": 0.3}
    ).json()
    assert all(p["threshold"] == 0.3 for p in body["predictions"])


# --------------------------------------------------------------------------
# documentation surface
# --------------------------------------------------------------------------


def test_openapi_schema_is_generated(served_app) -> None:
    schema = served_app.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert "/predict/batch" in schema["paths"]
    assert "CustomerRecord" in schema["components"]["schemas"]


def test_openapi_documents_the_closed_level_sets(served_app) -> None:
    """The accepted values are discoverable, not folklore."""
    schema = served_app.get("/openapi.json").json()
    record = schema["components"]["schemas"]["CustomerRecord"]
    contract = record["properties"]["Contract"]
    levels = contract.get("enum") or contract["allOf"][0].get("enum")
    assert set(levels) == set(config.CATEGORICAL_LEVELS["Contract"])
