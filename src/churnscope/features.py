"""Feature engineering for ChurnScope.

Two things live here:

``add_engineered_features``
    Derives extra columns from the cleaned frame. Every one of them is
    motivated by something visible in the exploratory analysis (see
    ``reports/EDA.md``) rather than added speculatively — the notes on
    each block say what the numbers showed.

``build_preprocessor``
    Assembles the scikit-learn :class:`~sklearn.compose.ColumnTransformer`
    that turns a feature frame into a numeric matrix: standardised
    numerics, one-hot categoricals. Day 3 reuses it inside every model
    pipeline so the same transformation is fit on the training fold only
    and carried into serving.

Nothing here reads from disk or looks at the target, so the whole module
is safe to apply inside a cross-validation fold.

Command line
------------
    python -m churnscope.features        # summarise the engineered frame
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnscope import config

logger = logging.getLogger(__name__)

# The six internet add-ons share a "No internet service" third level.
ADDON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Tenure in months. The churn rate falls monotonically and steeply across
# these edges (52.9% -> 35.9% -> 28.7% -> 20.4% -> 9.5%), so the bucket
# gives linear models the shape that a single tenure coefficient misses.
TENURE_BINS = [-0.01, 6, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-6", "7-12", "13-24", "25-48", "49+"]

# Payment methods that settle automatically. Electronic check churns at
# 45.3% against 15-17% for the two automatic methods, and the mailed /
# automatic split is more informative than the four raw levels alone.
AUTO_PAYMENT_METHODS = {"Bank transfer (automatic)", "Credit card (automatic)"}

NEW_CUSTOMER_MONTHS = 6

ENGINEERED_NUMERIC = [
    "avg_monthly_spend",
    "charge_delta",
    "num_addon_services",
    "monthly_per_service",
    "household_size",
]

ENGINEERED_CATEGORICAL = [
    "tenure_bucket",
    "is_month_to_month",
    "has_internet",
    "is_fiber",
    "auto_payment",
    "is_new_customer",
]

ENGINEERED_FEATURES = ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL

MODEL_NUMERIC_FEATURES = config.NUMERIC_FEATURES + ENGINEERED_NUMERIC
MODEL_CATEGORICAL_FEATURES = config.CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
MODEL_FEATURES = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the engineered columns appended.

    Expects the output of :func:`churnscope.data.clean` — numeric columns
    already coerced, categoricals already stripped. The target is never
    read, so this is safe inside a cross-validation fold.
    """
    _require_columns(df, config.FEATURES)
    out = df.copy()

    # --- spending shape -------------------------------------------------
    # TotalCharges / tenure recovers what the customer has *actually*
    # averaged per month, which drifts from the current MonthlyCharges
    # when the price has changed. tenure == 0 customers (the 11 with a
    # blank TotalCharges) have no history, so their current charge is the
    # best available estimate.
    tenure = out["tenure"].astype(float)
    monthly = out["MonthlyCharges"].astype(float)
    total = out["TotalCharges"].astype(float)

    avg = np.where(tenure > 0, total / np.maximum(tenure, 1), monthly)
    out["avg_monthly_spend"] = np.round(avg, 4)

    # Positive => currently paying more than the historical average, i.e.
    # a recent increase. Churners average a higher MonthlyCharges (74.44)
    # than stayers (61.27), so the direction of that gap is worth isolating.
    out["charge_delta"] = np.round(monthly - out["avg_monthly_spend"], 4)

    # --- service footprint ----------------------------------------------
    # Count of genuine add-ons. "No internet service" is not a "No"
    # choice — it is the absence of the option — so it counts as zero
    # either way, but keeping the distinction matters for has_internet.
    addons = out[ADDON_SERVICES].apply(lambda s: s.eq("Yes"))
    out["num_addon_services"] = addons.sum(axis=1).astype(int)

    # Spend per thing the customer actually gets. Fiber customers churn at
    # 41.9% while paying the most, so price-per-service separates "pays a
    # lot and gets a lot" from "pays a lot for little".
    service_count = (
        out["num_addon_services"]
        + out["PhoneService"].eq("Yes").astype(int)
        + out["InternetService"].ne("No").astype(int)
    )
    out["monthly_per_service"] = np.round(monthly / (1 + service_count), 4)

    # --- household --------------------------------------------------------
    # Partner and Dependents each shift churn by ~13-16 points in the same
    # direction; their sum is a compact stand-in for household attachment.
    out["household_size"] = (
        out["Partner"].eq("Yes").astype(int) + out["Dependents"].eq("Yes").astype(int)
    ).astype(int)

    # --- categorical flags ------------------------------------------------
    out["tenure_bucket"] = pd.cut(
        tenure, bins=TENURE_BINS, labels=TENURE_LABELS, right=True
    ).astype(str)
    out["is_new_customer"] = np.where(tenure <= NEW_CUSTOMER_MONTHS, "Yes", "No")
    out["is_month_to_month"] = np.where(out["Contract"].eq("Month-to-month"), "Yes", "No")
    out["has_internet"] = np.where(out["InternetService"].ne("No"), "Yes", "No")
    out["is_fiber"] = np.where(out["InternetService"].eq("Fiber optic"), "Yes", "No")
    out["auto_payment"] = np.where(out["PaymentMethod"].isin(AUTO_PAYMENT_METHODS), "Yes", "No")

    return out


def build_preprocessor(
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
) -> ColumnTransformer:
    """Build the fit-on-train-only transformer used by every model.

    Numerics are standardised; categoricals are one-hot encoded with
    unknown levels ignored, so a category unseen at training time becomes
    an all-zero block at serving time instead of raising.
    """
    numeric = list(MODEL_NUMERIC_FEATURES if numeric is None else numeric)
    categorical = list(MODEL_CATEGORICAL_FEATURES if categorical is None else categorical)

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scale", StandardScaler())]), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_xy(df: pd.DataFrame, target: str = "churn") -> tuple[pd.DataFrame, pd.Series]:
    """Split an engineered frame into the model feature matrix and target."""
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not present")
    _require_columns(df, MODEL_FEATURES)
    return df[MODEL_FEATURES].copy(), df[target].copy()


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Convenience: engineer features then split into ``(X, y)``."""
    return split_xy(add_engineered_features(df))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarise the engineered feature frame")
    parser.add_argument("--csv", default=None, help="raw CSV to read (default: configured path)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from churnscope import data

    frame = add_engineered_features(data.clean(data.load_raw(args.csv)))
    X, y = split_xy(frame)
    matrix = build_preprocessor().fit_transform(X)

    print(f"rows={len(X)} model_columns={X.shape[1]} encoded_columns={matrix.shape[1]}")
    print(f"engineered: {', '.join(ENGINEERED_FEATURES)}")
    print("\nchurn rate by engineered flag:")
    for column in ENGINEERED_CATEGORICAL:
        rates = frame.groupby(column, observed=True)["churn"].agg(["mean", "size"])
        rendered = ", ".join(
            f"{level}={row['mean']:.3f} (n={int(row['size'])})" for level, row in rates.iterrows()
        )
        print(f"  {column}: {rendered}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
