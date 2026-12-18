"""Model loading and inference for ChurnScope, independent of any web framework.

Everything the API needs that is not HTTP lives here: finding the trained
artifact, turning caller-supplied customer records into exactly the feature
frame the model was fit on, and scoring them.

The split matters for one reason. The expensive mistake in serving an ML
model is not a bad route handler, it is *train/serve skew* — the engineered
columns at request time drifting from the ones the model saw in training.
Keeping the feature path in a plain, importable module means it can be
tested directly against :func:`churnscope.data.clean` +
:func:`churnscope.features.add_engineered_features`, which is what
``tests/test_serving.py::test_serving_matches_training_feature_path`` does:
it pushes the tracked fixture down both paths and asserts the two engineered
frames are identical, column for column. A route test cannot prove that.

One deliberate divergence from training-time cleaning
-----------------------------------------------------
:func:`churnscope.data.clean` fills a blank ``TotalCharges`` with 0.0 and only
*warns* when the customer's tenure is non-zero. That leniency is correct for
training — dropping rows would bias the sample — but wrong for serving, where
a missing total on a 24-month customer is a caller bug that would otherwise be
answered with a confident probability computed from a fabricated
``avg_monthly_spend``. Here a missing ``TotalCharges`` is accepted only when
``tenure == 0`` (the genuine not-yet-billed case) and rejected otherwise.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from churnscope import config, features
from churnscope.train import METRICS_FILENAME, MODEL_FILENAME

logger = logging.getLogger(__name__)

#: Environment variable that overrides where the model artifact is read from.
#: Tests set it to a model trained on the tracked fixture; a container sets it
#: to wherever the artifact was mounted.
MODEL_PATH_ENV = "CHURNSCOPE_MODEL_PATH"

#: Largest batch accepted in one request. Scoring is vectorised, so this is a
#: guard on request size and memory, not on throughput.
MAX_BATCH_SIZE = 1000


class ModelUnavailableError(RuntimeError):
    """Raised when no trained artifact can be found or loaded."""


class InvalidRecordError(ValueError):
    """Raised when a record is well-formed but cannot be scored as given."""


def model_path() -> Path:
    """Where the model artifact is expected, honouring the env override."""
    override = os.environ.get(MODEL_PATH_ENV)
    if override:
        return Path(override)
    return config.MODELS_DIR / MODEL_FILENAME


@dataclass(frozen=True)
class ModelBundle:
    """A loaded artifact: the fitted pipeline plus how to use it.

    ``threshold`` is the operating point day 3 chose by maximising F1 on
    out-of-fold predictions. It travels with the model on purpose — a caller
    that hardcoded 0.5 would be using a cut that was never evaluated.
    """

    pipeline: Pipeline
    threshold: float
    model_name: str
    trained_at: str
    feature_names: list[str]
    path: Path

    @property
    def is_logistic_regression(self) -> bool:
        return self.model_name == "logistic_regression"


def load_bundle(path: Path | None = None) -> ModelBundle:
    """Load the artifact written by ``python -m churnscope.train``.

    Raises :class:`ModelUnavailableError` with an actionable message rather
    than a bare ``FileNotFoundError``: the artifact is deliberately
    git-ignored (it is a build output, not source), so "missing" is the
    normal state of a fresh clone and the fix is a command, not a bug report.
    """
    path = Path(path) if path is not None else model_path()
    if not path.exists():
        raise ModelUnavailableError(
            f"no model artifact at {path}. Train one with "
            "`python -m churnscope.train`, or point "
            f"${MODEL_PATH_ENV} at an existing artifact."
        )

    import joblib

    try:
        payload = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller as-is
        raise ModelUnavailableError(f"could not load {path}: {exc}") from exc

    if not isinstance(payload, Mapping) or "pipeline" not in payload:
        raise ModelUnavailableError(
            f"{path} is not a ChurnScope artifact (expected a mapping with a "
            "'pipeline' key, as written by churnscope.train)"
        )

    missing = [k for k in ("threshold", "model_name") if k not in payload]
    if missing:
        raise ModelUnavailableError(f"{path} is missing required keys: {missing}")

    return ModelBundle(
        pipeline=payload["pipeline"],
        threshold=float(payload["threshold"]),
        model_name=str(payload["model_name"]),
        trained_at=str(payload.get("trained_at", "unknown")),
        feature_names=list(payload.get("features", features.MODEL_FEATURES)),
        path=path,
    )


def load_metrics(path: Path | None = None) -> dict[str, Any] | None:
    """Read ``reports/metrics.json`` if it is present, else ``None``.

    The API reports holdout performance alongside its predictions so a
    consumer can see what the number it just received is worth. Those figures
    are read from the tracked metrics file — never restated in code, under the
    same no-drift rule the EDA, model and explainability reports follow.
    """
    path = Path(path) if path is not None else config.REPORTS_DIR / METRICS_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - corrupt file
        logger.warning("ignoring unreadable %s: %s", path, exc)
        return None


def _is_blank(value: Any) -> bool:
    """True for the several shapes "not supplied" arrives in.

    ``None`` from JSON, ``NaN`` from a pandas frame, and — the one that is
    easy to miss — a whitespace string, which is exactly how the published
    Telco CSV encodes the 11 blank ``TotalCharges`` cells. An earlier draft
    checked only None/NaN and let " " through to ``pd.to_numeric``, which
    turned it into NaN one layer deeper where the tenure-0 exemption no
    longer applied.
    """
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _validate_record(record: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Check one record's shape and resolve the TotalCharges special case."""
    missing = [c for c in config.FEATURES if c not in record]
    if missing:
        raise InvalidRecordError(f"record {index} is missing fields: {missing}")

    row = {column: record[column] for column in config.FEATURES}

    tenure = row["tenure"]
    if _is_blank(tenure):
        raise InvalidRecordError(f"record {index}: tenure is required")
    if _is_blank(row["TotalCharges"]):
        if float(tenure) != 0:
            raise InvalidRecordError(
                f"record {index}: TotalCharges is required when tenure > 0 "
                f"(got tenure={tenure}). Training fills blanks with 0.0 for the "
                "11 not-yet-billed customers only; guessing it here would "
                "fabricate avg_monthly_spend."
            )
        row["TotalCharges"] = 0.0
    return row


def to_raw_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build the cleaned-equivalent frame from caller records.

    The result matches what :func:`churnscope.data.clean` produces for the
    same customers — same columns, same dtypes — minus the target, which a
    serving caller by definition does not have.
    """
    if not records:
        raise InvalidRecordError("no records supplied")
    if len(records) > MAX_BATCH_SIZE:
        raise InvalidRecordError(
            f"{len(records)} records exceeds the batch limit of {MAX_BATCH_SIZE}"
        )

    rows = [_validate_record(record, i) for i, record in enumerate(records)]
    frame = pd.DataFrame(rows, columns=config.FEATURES)

    # Mirror clean(): numerics coerced, categoricals stripped strings.
    for column in config.NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[config.NUMERIC_FEATURES].isna().any().any():
        bad = frame[config.NUMERIC_FEATURES].isna().sum()
        offenders = sorted(bad[bad > 0].index)
        raise InvalidRecordError(f"non-numeric values in {offenders}")
    for column in config.CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(str).str.strip()

    return frame.reset_index(drop=True)


def to_feature_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Records -> the exact model input matrix, engineered columns included."""
    engineered = features.add_engineered_features(to_raw_frame(records))
    return engineered[features.MODEL_FEATURES].copy()


def risk_band(probability: float, threshold: float) -> str:
    """A coarse label derived from the model's own operating threshold.

    This is presentation, not calibration. The bands are anchored to the
    threshold rather than to round numbers so they move with the model if a
    later retrain picks a different cut: below half the threshold is "low",
    below it "medium", above it "high", and beyond the midpoint of
    ``[threshold, 1]`` "critical". No claim is made that a "high" customer
    churns at any particular rate — for that, read ``reports/MODELS.md``,
    where precision and recall at this threshold are reported on the holdout.
    """
    if probability >= threshold + (1.0 - threshold) / 2:
        return "critical"
    if probability >= threshold:
        return "high"
    if probability >= threshold / 2:
        return "medium"
    return "low"


def predict_proba(bundle: ModelBundle, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Positive-class probabilities for the supplied records."""
    X = to_feature_frame(records)
    pipeline = bundle.pipeline
    if hasattr(pipeline, "predict_proba"):
        return np.asarray(pipeline.predict_proba(X))[:, 1]
    scores = np.asarray(pipeline.decision_function(X))
    return 1.0 / (1.0 + np.exp(-scores))


def predict(
    bundle: ModelBundle,
    records: Sequence[Mapping[str, Any]],
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Score records and describe each result.

    ``threshold`` overrides the model's own operating point for this call —
    useful when a retention team wants to trade precision for reach. The
    threshold actually applied is echoed back in every result, so a consumer
    never has to guess which cut produced the flag.
    """
    cut = bundle.threshold if threshold is None else float(threshold)
    if not 0.0 < cut < 1.0:
        raise InvalidRecordError(f"threshold must lie in (0, 1); got {cut}")

    proba = predict_proba(bundle, records)
    results = []
    for record, p in zip(records, proba, strict=True):
        value = round(float(p), 6)
        results.append(
            {
                "customer_id": record.get(config.ID_COLUMN),
                "churn_probability": value,
                "threshold": round(cut, 4),
                "will_churn": bool(value >= cut),
                "risk_band": risk_band(value, cut),
            }
        )
    return results
