"""FastAPI application serving the ChurnScope model.

Run it with::

    python -m churnscope.train          # produce models/churn_model.joblib
    uvicorn churnscope.api:app --reload # http://127.0.0.1:8000/docs

Endpoints
---------
``GET  /health``         liveness — 200 even with no model loaded
``GET  /ready``          readiness — 200 only when a request can be scored
``GET  /model``          what is served, and its holdout performance
``POST /predict``        score one customer
``POST /predict/batch``  score up to 1000 customers in one call

Design notes
------------
*Liveness and readiness are separate.* The model artifact is a build output
and is git-ignored, so "no model" is the normal state of a fresh clone, not a
crash. ``/health`` therefore reports the process is alive while
``/ready`` reports whether it can do its job — which is what an orchestrator
needs to tell "restart me" apart from "don't route to me yet".

*A missing model is a 503, not a 500.* It is a deployment state with a known
fix, and the response body carries the command that fixes it.

*The model loads once, at startup, not per request.* Deserialising the
pipeline on every call would dominate the latency of what is otherwise a
single vectorised sklearn transform. Loading is wrapped so that a failure
leaves the app serving ``/health`` and a descriptive ``/ready`` instead of
refusing to boot — an API that cannot start cannot tell you why it cannot
start.

*Predictions carry their own provenance.* Every response names the model and
when it was trained, and every prediction echoes the threshold actually
applied. A probability without its operating point is not actionable, and a
consumer should never have to assume 0.5 — the served cut was chosen on
out-of-fold predictions and is usually not 0.5.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from churnscope import config, features, serving
from churnscope.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    HoldoutSummary,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ReadinessResponse,
)

logger = logging.getLogger(__name__)


def _package_version() -> str:
    try:
        return version("churnscope")
    except PackageNotFoundError:  # pragma: no cover - source checkout without install
        return "0.0.0+unknown"


#: Module-level state. A dict rather than globals so tests can reset it, and
#: so the lifespan handler and the route handlers agree on one object.
STATE: dict[str, Any] = {"bundle": None, "error": None, "metrics": None}


def load_model_into_state(state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Attempt to load the artifact, recording either it or why it failed.

    Never raises: a serving process that exits on a missing model is harder to
    diagnose than one that starts and says what is wrong.
    """
    state = STATE if state is None else state
    try:
        state["bundle"] = serving.load_bundle()
        state["error"] = None
        logger.info(
            "loaded %s (trained %s, threshold %.2f) from %s",
            state["bundle"].model_name,
            state["bundle"].trained_at,
            state["bundle"].threshold,
            state["bundle"].path,
        )
    except serving.ModelUnavailableError as exc:
        state["bundle"] = None
        state["error"] = str(exc)
        logger.warning("starting without a model: %s", exc)
    state["metrics"] = serving.load_metrics()
    return state


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_into_state()
    yield
    STATE["bundle"] = None


app = FastAPI(
    title="ChurnScope API",
    version=_package_version(),
    summary="Churn probabilities for telco customers, with the operating "
    "threshold and holdout performance that give them meaning.",
    description=__doc__,
    lifespan=lifespan,
)


def _require_bundle() -> serving.ModelBundle:
    """The loaded bundle, or a 503 explaining how to produce one."""
    bundle = STATE.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=STATE.get("error") or "no model loaded",
        )
    return bundle


@app.exception_handler(serving.InvalidRecordError)
async def _invalid_record_handler(request: Request, exc: serving.InvalidRecordError):
    """Surface a record the schema accepted but the feature path rejected.

    422 rather than 500: the request was syntactically fine and the fault is
    in its content, which is the same class of problem pydantic reports.
    """
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness. 200 whenever the process is running."""
    return HealthResponse(
        status="ok",
        version=_package_version(),
        model_loaded=STATE.get("bundle") is not None,
    )


@app.get("/ready", response_model=ReadinessResponse, tags=["ops"])
def ready() -> JSONResponse:
    """Readiness. 503 until a model is loaded, with the reason."""
    bundle = STATE.get("bundle")
    if bundle is None:
        body = ReadinessResponse(
            status="unavailable",
            model_loaded=False,
            detail=STATE.get("error") or "no model loaded",
        )
        return JSONResponse(status_code=503, content=body.model_dump())
    return JSONResponse(
        status_code=200,
        content=ReadinessResponse(status="ready", model_loaded=True).model_dump(),
    )


def _holdout_summary(metrics: dict[str, Any] | None) -> HoldoutSummary | None:
    """Pull holdout figures out of metrics.json without restating any number.

    Same no-drift discipline as the markdown reports: if the file is absent or
    shaped differently than expected, the API says nothing about performance
    rather than quoting a figure from code.
    """
    if not metrics:
        return None
    try:
        selected = metrics["selected_model"]
        holdout = selected["holdout"]
        point = holdout["at_selected_threshold"]
        return HoldoutSummary(
            rows=int(metrics["data"]["holdout_rows"]),
            roc_auc=float(holdout["roc_auc"]),
            pr_auc=float(holdout["pr_auc"]),
            precision_at_threshold=float(point["precision"]),
            recall_at_threshold=float(point["recall"]),
            f1_at_threshold=float(point["f1"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("metrics.json present but not in the expected shape: %s", exc)
        return None


@app.get("/model", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    """Describe the served model and what its predictions are worth."""
    bundle = _require_bundle()
    metrics = STATE.get("metrics")
    synthetic = None
    if metrics:
        synthetic = bool(metrics.get("data", {}).get("synthetic", False))
    return ModelInfoResponse(
        model_name=bundle.model_name,
        trained_at=bundle.trained_at,
        operating_threshold=round(bundle.threshold, 4),
        n_model_features=len(features.MODEL_FEATURES),
        n_raw_features=len(config.FEATURES),
        selection_note=(
            "Selected on mean cross-validated ROC-AUC. The three real candidates "
            "in reports/MODELS.md are separated by less than one fold standard "
            "deviation and are not statistically distinguishable; this one won "
            "the tie-break and is the cheapest to serve."
        ),
        holdout=_holdout_summary(metrics),
        trained_on_synthetic_data=synthetic,
    )


@app.post("/predict", response_model=PredictResponse, tags=["model"])
def predict(request: PredictRequest) -> PredictResponse:
    """Score a single customer."""
    bundle = _require_bundle()
    results = serving.predict(bundle, [request.customer.to_record()], threshold=request.threshold)
    return PredictResponse(
        prediction=results[0],
        model_name=bundle.model_name,
        model_trained_at=bundle.trained_at,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["model"])
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Score up to 1000 customers in one call.

    Scoring is one vectorised pass over the whole batch, not a loop of single
    predictions — the per-call cost here is the HTTP round trip, not the model.
    """
    bundle = _require_bundle()
    records = [customer.to_record() for customer in request.customers]
    results = serving.predict(bundle, records, threshold=request.threshold)
    return BatchPredictResponse(
        predictions=results,
        count=len(results),
        flagged=sum(1 for r in results if r["will_churn"]),
        model_name=bundle.model_name,
        model_trained_at=bundle.trained_at,
    )
