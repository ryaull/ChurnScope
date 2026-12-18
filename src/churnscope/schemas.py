"""Pydantic request and response models for the ChurnScope API.

The schema is the API's contract, and it is deliberately strict in two ways.

**Categorical levels are closed.** Every categorical field is typed as a
``Literal`` built from :data:`churnscope.config.CATEGORICAL_LEVELS`, so
``"Fiber Optic"`` (wrong case) or ``"fibre optic"`` is a 422 naming the field
and the accepted values. The training preprocessor uses
``OneHotEncoder(handle_unknown="ignore")``, which would otherwise answer a
typo with a confident probability computed from a silently zeroed feature —
the encoder is the net that keeps the model from crashing, not the contract.

**Unknown fields are rejected.** ``extra="forbid"`` means a caller who sends
``"Tenure"`` or ``"monthly_charges"`` is told so, instead of having the real
field fall back to a default that does not exist. Combined with the closed
levels, a request that validates is a request the model can score as trained.

Field names mirror the published dataset's columns (``tenure``,
``MonthlyCharges``, ``SeniorCitizen``) rather than being renamed to snake
case. Serving is a thin layer over a model fit on those exact names, and one
spelling end to end is one fewer place for skew to hide.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from churnscope import config, serving

_LEVELS = config.CATEGORICAL_LEVELS


def _literal(column: str) -> Any:
    """Build a Literal type from the declared levels of one column."""
    return Literal[tuple(_LEVELS[column])]  # type: ignore[misc]


class CustomerRecord(BaseModel):
    """One customer as a caller supplies them — the 19 raw dataset features.

    Engineered features are *not* accepted. They are derived server-side by
    :func:`churnscope.serving.to_feature_frame`, from the same code the
    training run used; letting a caller supply ``monthly_per_service``
    directly would be the easiest possible way to introduce skew.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        },
    )

    customerID: str | None = Field(
        default=None,
        max_length=64,
        description="Optional identifier, echoed back in the response. Never a "
        "model input — training drops it.",
    )

    gender: _literal("gender") = Field(description="Reported gender.")
    SeniorCitizen: Literal[0, 1] = Field(description="1 if the customer is a senior citizen.")
    Partner: _literal("Partner")
    Dependents: _literal("Dependents")
    tenure: Annotated[int, Field(ge=0, le=120, description="Months with the company.")]
    PhoneService: _literal("PhoneService")
    MultipleLines: _literal("MultipleLines")
    InternetService: _literal("InternetService")
    OnlineSecurity: _literal("OnlineSecurity")
    OnlineBackup: _literal("OnlineBackup")
    DeviceProtection: _literal("DeviceProtection")
    TechSupport: _literal("TechSupport")
    StreamingTV: _literal("StreamingTV")
    StreamingMovies: _literal("StreamingMovies")
    Contract: _literal("Contract")
    PaperlessBilling: _literal("PaperlessBilling")
    PaymentMethod: _literal("PaymentMethod")
    MonthlyCharges: Annotated[float, Field(ge=0, le=1000)]
    TotalCharges: Annotated[float | None, Field(default=None, ge=0, le=100000)] = None

    @model_validator(mode="after")
    def _total_charges_required_unless_new(self) -> CustomerRecord:
        """Accept a missing TotalCharges only for not-yet-billed customers.

        Mirrors :mod:`churnscope.serving`, which explains the reasoning: the
        training cleaner fills blanks with 0.0 because dropping rows would
        bias the sample, but at serving time a missing total on a tenured
        customer is a caller bug, and answering it would mean inventing the
        customer's spending history.
        """
        if self.TotalCharges is None and self.tenure != 0:
            raise ValueError(
                "TotalCharges is required unless tenure is 0 (a customer who has "
                "not been billed yet)"
            )
        return self

    def to_record(self) -> dict[str, Any]:
        """Plain dict for :mod:`churnscope.serving`, blanks resolved."""
        data = self.model_dump()
        if data["TotalCharges"] is None:
            data["TotalCharges"] = 0.0
        return data


class PredictRequest(BaseModel):
    """A single-customer prediction request."""

    model_config = ConfigDict(extra="forbid")

    customer: CustomerRecord
    threshold: Annotated[float | None, Field(default=None, gt=0.0, lt=1.0)] = Field(
        default=None,
        description="Override the model's own operating threshold for this call. "
        "Omit to use the F1-maximising cut chosen on out-of-fold predictions.",
    )


class BatchPredictRequest(BaseModel):
    """Several customers in one call."""

    model_config = ConfigDict(extra="forbid")

    customers: Annotated[
        list[CustomerRecord],
        Field(min_length=1, max_length=serving.MAX_BATCH_SIZE),
    ]
    threshold: Annotated[float | None, Field(default=None, gt=0.0, lt=1.0)] = None


class Prediction(BaseModel):
    """One scored customer."""

    customer_id: str | None = Field(description="Echo of the submitted customerID, if any.")
    churn_probability: float = Field(description="Model probability of churn, in [0, 1].")
    threshold: float = Field(description="The cut actually applied to produce will_churn.")
    will_churn: bool = Field(description="churn_probability >= threshold.")
    risk_band: Literal["low", "medium", "high", "critical"] = Field(
        description="Coarse label derived from the threshold. Presentation, not "
        "calibration — see reports/MODELS.md for precision and recall at this cut."
    )


class PredictResponse(BaseModel):
    """Response to a single prediction, with the model that produced it."""

    prediction: Prediction
    model_name: str
    model_trained_at: str


class BatchPredictResponse(BaseModel):
    """Response to a batch prediction."""

    predictions: list[Prediction]
    count: int
    flagged: int = Field(description="How many predictions came back will_churn=true.")
    model_name: str
    model_trained_at: str


class HealthResponse(BaseModel):
    """Liveness. Answers 200 whether or not a model is loaded."""

    status: Literal["ok"]
    version: str
    model_loaded: bool


class ReadinessResponse(BaseModel):
    """Readiness. 200 only when the service can actually score a request."""

    status: Literal["ready", "unavailable"]
    model_loaded: bool
    detail: str | None = None


class HoldoutSummary(BaseModel):
    """Performance of the served model on data it never saw in training."""

    rows: int
    roc_auc: float
    pr_auc: float
    precision_at_threshold: float
    recall_at_threshold: float
    f1_at_threshold: float


class ModelInfoResponse(BaseModel):
    """What is being served, and what its predictions are worth."""

    model_name: str
    trained_at: str
    operating_threshold: float
    n_model_features: int
    n_raw_features: int
    selection_note: str
    holdout: HoldoutSummary | None = Field(
        default=None,
        description="Read from reports/metrics.json; null if that file is absent.",
    )
    trained_on_synthetic_data: bool | None = None
