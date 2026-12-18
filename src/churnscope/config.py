"""Project paths and dataset constants.

Paths are resolved relative to the repository root so that scripts,
notebooks and tests all agree on where data lives.
"""

from __future__ import annotations

from pathlib import Path

# src/churnscope/config.py -> src/churnscope -> src -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_CSV = RAW_DIR / "telco_customer_churn.csv"
PROCESSED_CSV = PROCESSED_DIR / "telco_clean.csv"

# IBM Telco Customer Churn — 7043 rows, 21 columns.
# Served from the IBM sample-data repository on GitHub.
TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
# sha256 of the file as fetched on 2026-12-14; used to detect upstream drift.
TELCO_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Allowed categorical levels.
#
# Day 5 needs these to validate serving requests at the edge: the training
# preprocessor uses OneHotEncoder(handle_unknown="ignore"), which turns an
# unrecognised level into an all-zero block rather than an error. That is the
# right behaviour for a model that must not crash, but it is the wrong
# behaviour for an API — a typo in "Fiber optic" would otherwise be answered
# with a confident-looking probability computed from a silently dropped
# feature. The encoder stays the safety net; this is the contract.
#
# Levels are the published values of the IBM Telco dataset. `tests/test_data.py`
# checks the tracked fixture against them, so a drift in the upstream file
# fails the suite instead of reaching serving.
# ---------------------------------------------------------------------------
YES_NO = ["Yes", "No"]

CATEGORICAL_LEVELS: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
