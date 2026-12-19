"""Per-customer explanations for records that arrive at serving time.

Day 4's :mod:`churnscope.explain` answers a *population* question: it refits
the selected model, explains the whole holdout, and writes a report. That is
the right shape for a batch analysis and the wrong shape for a dashboard,
which has one hand-entered customer, no labels for them, and no appetite for
refitting anything.

This module is the serving-time counterpart. It takes the artifact
:mod:`churnscope.serving` already loaded, explains records that came in as
plain dictionaries, and returns drivers in a form a UI can render. The SHAP
machinery itself is reused rather than reimplemented —
:func:`churnscope.explain.compute_shap`,
:func:`churnscope.explain.additivity_error` and
:func:`churnscope.explain.map_encoded_columns` all do their day-4 jobs here —
so a change to how attributions are computed cannot drift between the report
and the dashboard.

Two things need care at serving time.

**A background set is required, and it is not free.** SHAP measures each
contribution against a reference population, so an explanation is only as
meaningful as the sample it is measured against. The real dataset is
git-ignored, which means a fresh clone has none, and silently falling back to
synthetic data would produce confident-looking attributions measured against
invented customers. :func:`load_background` therefore reports where its rows
came from, and every payload it feeds carries ``synthetic_background`` so the
caller can say so on screen.

**Per-column attributions are not per-driver attributions.** The feature set
is deliberately redundant — ``is_fiber`` restates part of ``InternetService``,
``auto_payment`` restates part of ``PaymentMethod`` — and SHAP's symmetry
axiom splits a shared signal evenly between the columns that carry it. Day 4
measured that split and re-summed each pair before quoting it. A per-customer
view has the same obligation, so contributions are folded onto
:data:`DRIVER_GROUPS` before anything is ranked: a dashboard that listed
``is_fiber`` and ``InternetService`` as two middling drivers would be showing
one large driver cut in half.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from churnscope import config, data, explain, features, serving

#: Rows drawn for the SHAP reference population. Matches day 4's batch run so
#: a dashboard explanation is measured against the same size of reference as
#: ``reports/EXPLAINABILITY.md``.
BACKGROUND_ROWS = explain.BACKGROUND_ROWS

#: Drivers a person can act on, and the model columns that carry each one.
#:
#: Grouping follows the rule day 4 established: columns that are two names for
#: one fact are summed before being quoted. Four of these groups are day 4's
#: own measured sets — ``internet_service`` and ``tenure_profile`` come from
#: :data:`churnscope.explain.REDUNDANT_GROUPS`, ``price`` is its
#: :data:`churnscope.explain.PRICE_COLUMNS` block. The rest are redundant *by
#: construction*: ``auto_payment`` is a function of ``PaymentMethod`` and
#: ``household_size`` is the sum of ``Partner`` and ``Dependents``, so their
#: attributions describe the same underlying choice.
#:
#: Every model feature not named here is its own driver. ``tests`` assert that
#: no feature appears in two groups and that grouping preserves the total, so
#: this table cannot quietly lose or double-count a contribution.
DRIVER_GROUPS: dict[str, list[str]] = {
    "internet_service": ["InternetService", "is_fiber", "has_internet"],
    "contract": ["Contract", "is_month_to_month"],
    "tenure_profile": ["tenure", "tenure_bucket", "is_new_customer"],
    "price": explain.PRICE_COLUMNS,
    "payment_method": ["PaymentMethod", "auto_payment"],
    "household": ["Partner", "Dependents", "household_size"],
}

#: Human-readable labels, and a one-line note on *why* a group exists where
#: the grouping would otherwise look like a liberty taken with the features.
GROUP_LABELS: dict[str, str] = {
    "internet_service": "Internet service",
    "contract": "Contract type",
    "tenure_profile": "Tenure",
    "price": "Price (all charge columns)",
    "payment_method": "Payment method",
    "household": "Household",
}

GROUP_NOTES: dict[str, str] = {
    "internet_service": "InternetService + the is_fiber / has_internet flags, which restate it.",
    "contract": "Contract + the is_month_to_month flag, which restates it.",
    "tenure_profile": "tenure + its bucket and the is_new_customer flag.",
    "price": (
        "MonthlyCharges, TotalCharges, avg_monthly_spend, monthly_per_service and "
        "charge_delta summed: the individual price signs are not readable alone."
    ),
    "payment_method": "PaymentMethod + the auto_payment flag derived from it.",
    "household": "Partner, Dependents and the household_size sum of the two.",
}


def _group_of_feature() -> dict[str, str]:
    """Model feature -> driver name, with ungrouped features mapping to self."""
    mapping: dict[str, str] = {}
    for group, members in DRIVER_GROUPS.items():
        for member in members:
            mapping[member] = group
    return mapping


GROUP_OF_FEATURE: dict[str, str] = _group_of_feature()


def driver_name(feature: str) -> str:
    """The driver a model feature is reported under."""
    return GROUP_OF_FEATURE.get(feature, feature)


def driver_label(name: str) -> str:
    """Display label for a driver name."""
    return GROUP_LABELS.get(name, name)


# --------------------------------------------------------------------------
# background population
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Background:
    """A reference population for SHAP, plus where it came from.

    ``frame`` is model-ready (the engineered columns in
    :data:`churnscope.features.MODEL_FEATURES`). ``labels`` is the churn
    column when the source had one — the dashboard's cohort view uses it to
    check the model's price sign against the data, exactly as day 4 does —
    and ``None`` otherwise.
    """

    frame: pd.DataFrame
    labels: pd.Series | None
    synthetic: bool
    origin: str
    rows: int

    @property
    def caveat(self) -> str | None:
        """A sentence to show the reader, or ``None`` when the data is real."""
        if not self.synthetic:
            return None
        return (
            "Explanations are measured against SYNTHETIC background customers "
            "(the real dataset is not present in this checkout). Effect sizes "
            "are invented. Fetch the real data with "
            "`python -m churnscope.data fetch` for meaningful attributions."
        )


def load_background(
    path: Path | None = None,
    n_rows: int = BACKGROUND_ROWS,
    seed: int = config.RANDOM_STATE,
) -> Background:
    """Build a reference population, preferring the real dataset.

    With no ``path``, the fetched dataset at :data:`churnscope.config.RAW_CSV`
    is used when present and an in-memory synthetic sample otherwise. Nothing
    is downloaded — a dashboard that silently reached for the network while
    rendering a page would be a surprise, and the fallback is reported rather
    than hidden.

    An explicitly supplied ``path`` that does not exist is an error, not a
    reason to fall back: the caller named a file, and quietly substituting
    invented customers for it would be the worst possible answer.
    """
    if n_rows < 1:
        raise ValueError(f"n_rows must be positive; got {n_rows}")

    if path is not None and not Path(path).exists():
        raise FileNotFoundError(f"background CSV not found: {path}")

    source = Path(path) if path is not None else config.RAW_CSV
    if source.exists():
        frame = data.clean(data.load_raw(source))
        synthetic = bool(frame.attrs.get("synthetic", False))
        origin = str(source)
    else:
        frame = data.clean(data.make_synthetic(n=max(n_rows, 500), seed=seed))
        synthetic = True
        origin = "churnscope.data.make_synthetic (real dataset not present)"

    if len(frame) > n_rows:
        frame = frame.sample(n=n_rows, random_state=seed).reset_index(drop=True)

    labels = frame["churn"].reset_index(drop=True) if "churn" in frame.columns else None
    engineered = features.add_engineered_features(frame)
    return Background(
        frame=engineered[features.MODEL_FEATURES].reset_index(drop=True),
        labels=labels,
        synthetic=synthetic,
        origin=origin,
        rows=len(frame),
    )


# --------------------------------------------------------------------------
# explanation
# --------------------------------------------------------------------------
def _grouped_contributions(
    shap_result: dict[str, Any],
    row: int,
) -> dict[str, float]:
    """One customer's attributions, folded onto driver groups."""
    values = shap_result["values"][row]
    sources = explain.map_encoded_columns(shap_result["encoded_names"])
    totals: dict[str, float] = {}
    for index, source in enumerate(sources):
        name = driver_name(source)
        totals[name] = totals.get(name, 0.0) + float(values[index])
    return totals


def drivers_for_row(
    shap_result: dict[str, Any],
    X_explain: pd.DataFrame,
    row: int,
    top: int = 6,
) -> list[dict[str, Any]]:
    """Ranked drivers for one customer, largest absolute effect first.

    Each entry carries the log-odds contribution, the direction it pushes,
    and the customer's own values for the columns behind it — a grouped
    driver is only readable if the reader can see what went into it.
    """
    totals = _grouped_contributions(shap_result, row)
    ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    original = X_explain.iloc[row]

    out = []
    for name, contribution in ranked:
        members = DRIVER_GROUPS.get(name, [name])
        shown = {m: original[m] for m in members if m in X_explain.columns}
        out.append(
            {
                "driver": name,
                "label": driver_label(name),
                "note": GROUP_NOTES.get(name),
                "values": {k: explain._render_value(v) for k, v in shown.items()},
                "shap_log_odds": round(float(contribution), 4),
                "direction": "toward churn" if contribution > 0 else "toward staying",
            }
        )
    return out


def score_and_explain(
    bundle: serving.ModelBundle,
    records: Sequence[Mapping[str, Any]],
    background: Background,
    threshold: float | None = None,
    top: int = 6,
) -> dict[str, Any]:
    """Score records and explain each one against ``background``.

    The scores come from :func:`churnscope.serving.predict`, not from a second
    code path — the probability shown beside an explanation is the same number
    the API would return for the same record, by construction.

    ``additivity_error`` is recomputed here rather than taken on trust from the
    day-4 report: base value + the summed contributions must reproduce the
    model's own logit for *these* customers. A dashboard that drew a waterfall
    not adding up to the prediction would be the easiest wrong thing to ship,
    and this is the number that rules it out.
    """
    predictions = serving.predict(bundle, records, threshold=threshold)
    X_explain = serving.to_feature_frame(records)

    shap_result = explain.compute_shap(bundle.pipeline, X_explain, background.frame)
    error = explain.additivity_error(bundle.pipeline, shap_result, X_explain)
    base = float(shap_result["base_value"])

    cases = []
    for row, prediction in enumerate(predictions):
        contributions = shap_result["values"][row]
        cases.append(
            {
                **prediction,
                "base_log_odds": round(base, 4),
                "total_log_odds": round(base + float(contributions.sum()), 4),
                "drivers": drivers_for_row(shap_result, X_explain, row, top=top),
            }
        )

    return {
        "model_name": bundle.model_name,
        "explainer": shap_result["kind"],
        "background_rows": background.rows,
        "background_origin": background.origin,
        "synthetic_background": background.synthetic,
        "additivity_error": error,
        "cases": cases,
    }


# --------------------------------------------------------------------------
# cohort scoring
# --------------------------------------------------------------------------
def score_frame(
    bundle: serving.ModelBundle,
    frame: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Score a cleaned frame through the serving path, in batches.

    Going through :func:`churnscope.serving.predict` rather than calling the
    pipeline directly keeps the cohort view on the same feature path as the
    API, and means the batch limit is respected instead of bypassed.
    """
    records = frame[config.FEATURES].to_dict("records")
    rows: list[dict[str, Any]] = []
    for start in range(0, len(records), serving.MAX_BATCH_SIZE):
        chunk = records[start : start + serving.MAX_BATCH_SIZE]
        rows.extend(serving.predict(bundle, chunk, threshold=threshold))

    scored = frame.reset_index(drop=True).copy()
    scored["churn_probability"] = [r["churn_probability"] for r in rows]
    scored["risk_band"] = [r["risk_band"] for r in rows]
    scored["will_churn"] = [r["will_churn"] for r in rows]
    return scored


def cohort_rates(scored: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean predicted probability, and the actual rate when labels exist.

    Reported side by side on purpose: a column where the model's average
    prediction tracks the observed rate is one it has learned; a gap is worth
    seeing rather than smoothing over.
    """
    if column not in scored.columns:
        raise KeyError(f"{column!r} is not a column of the scored frame")

    grouped = scored.groupby(column, observed=True)
    out = pd.DataFrame(
        {
            "customers": grouped.size(),
            "mean_predicted": grouped["churn_probability"].mean().round(4),
        }
    )
    if "churn" in scored.columns:
        out["actual_rate"] = grouped["churn"].mean().round(4)
    return out.reset_index().sort_values("mean_predicted", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------
# example records
# --------------------------------------------------------------------------
def _preset(**overrides: Any) -> dict[str, Any]:
    """A complete, valid record built from a deliberately middling baseline."""
    base: dict[str, Any] = {
        "tenure": 24,
        "MonthlyCharges": 70.0,
        "TotalCharges": 1680.0,
        "SeniorCitizen": 0,
        "gender": "Female",
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
    }
    base.update(overrides)
    return base


#: Starting points for the dashboard form. The first two are the records day 5
#: verified the API against end to end over HTTP, so they are the two cases
#: whose behaviour is already documented in the repo.
PRESETS: dict[str, dict[str, Any]] = {
    "High risk (new, month-to-month, fiber, e-check)": _preset(
        tenure=2,
        MonthlyCharges=95.0,
        TotalCharges=190.0,
        InternetService="Fiber optic",
        Contract="Month-to-month",
        PaymentMethod="Electronic check",
        MultipleLines="Yes",
    ),
    "Low risk (long tenure, two-year, DSL, bank transfer)": _preset(
        tenure=68,
        MonthlyCharges=60.0,
        TotalCharges=4080.0,
        Partner="Yes",
        Dependents="Yes",
        OnlineSecurity="Yes",
        TechSupport="Yes",
        Contract="Two year",
        PaymentMethod="Bank transfer (automatic)",
    ),
    "Middle of the road (one-year DSL)": _preset(),
    "Never billed (tenure 0)": _preset(tenure=0, TotalCharges=None, Contract="Month-to-month"),
}
