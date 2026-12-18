"""Unit tests for the API schema objects themselves.

``tests/test_api.py`` checks that invalid requests come back as 422 over
HTTP; this file checks the model objects directly, where the assertions can
be about the contract rather than about status codes.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from churnscope import config, features, schemas


def _example() -> dict:
    return dict(schemas.CustomerRecord.model_config["json_schema_extra"]["example"])


def test_the_documented_example_validates() -> None:
    """The example shown in /docs must itself be a legal request.

    An example that does not validate is worse than none: it is the first
    thing a caller copies.
    """
    record = schemas.CustomerRecord(**_example())
    assert record.customerID == "7590-VHVEG"


def test_record_fields_are_exactly_the_raw_features_plus_the_id() -> None:
    """The schema accepts raw columns only — never engineered ones.

    Letting a caller supply ``monthly_per_service`` directly would be the
    shortest path to train/serve skew, since the server would then trust a
    number it did not derive.
    """
    fields = set(schemas.CustomerRecord.model_fields)
    assert fields == set(config.FEATURES) | {config.ID_COLUMN}
    assert not fields & set(features.ENGINEERED_FEATURES)


def test_to_record_resolves_a_blank_total_for_a_new_customer() -> None:
    payload = _example()
    payload["tenure"] = 0
    payload["TotalCharges"] = None
    assert schemas.CustomerRecord(**payload).to_record()["TotalCharges"] == 0.0


def test_to_record_keeps_every_feature_the_model_needs() -> None:
    record = schemas.CustomerRecord(**_example()).to_record()
    assert set(config.FEATURES) <= set(record)


@pytest.mark.parametrize("column", sorted(config.CATEGORICAL_LEVELS))
def test_every_declared_level_is_accepted(column: str) -> None:
    """Each level in the contract really is accepted by the schema."""
    for level in config.CATEGORICAL_LEVELS[column]:
        payload = _example()
        payload[column] = level
        schemas.CustomerRecord(**payload)


@pytest.mark.parametrize("column", sorted(config.CATEGORICAL_LEVELS))
def test_an_undeclared_level_is_rejected(column: str) -> None:
    payload = _example()
    payload[column] = "Definitely Not A Level"
    with pytest.raises(ValidationError):
        schemas.CustomerRecord(**payload)


def test_batch_request_enforces_the_serving_batch_limit() -> None:
    """The schema limit and the serving limit are the same number.

    They are declared once, in :data:`churnscope.serving.MAX_BATCH_SIZE`, so
    the HTTP layer cannot drift from what the inference layer will accept.
    """
    from churnscope import serving

    field = schemas.BatchPredictRequest.model_fields["customers"]
    maxima = [m.max_length for m in field.metadata if hasattr(m, "max_length")]
    assert serving.MAX_BATCH_SIZE in maxima
