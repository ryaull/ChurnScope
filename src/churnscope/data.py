"""Dataset acquisition and cleaning for ChurnScope.

The project uses the IBM Telco Customer Churn dataset (7043 customers,
21 columns, ~26.5% churn). The raw CSV is downloaded on demand into
``data/raw/`` and is deliberately not committed to the repository.

If the dataset cannot be reached (offline CI, blocked network), a
documented synthetic generator produces a structurally identical frame
so that the rest of the pipeline remains runnable. Synthetic data is
always labelled as such and must never be reported as real results.

Command line
------------
    python -m churnscope.data fetch        # download the raw CSV
    python -m churnscope.data clean        # write data/processed/telco_clean.csv
    python -m churnscope.data synthetic    # write a synthetic raw CSV
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from churnscope import config

logger = logging.getLogger(__name__)

# Synthetic frames are structurally identical to the real CSV by design, so
# nothing in the data itself distinguishes them. A sidecar marker file written
# next to the CSV carries that fact instead, and ``load_raw`` turns it into
# ``frame.attrs["synthetic"]`` so every downstream report can label the run.
# Without this, synthetic numbers would be indistinguishable from results
# about real customers once they reach reports/metrics.json.
SYNTHETIC_MARKER_SUFFIX = ".synthetic.json"


def synthetic_marker_path(csv_path: Path) -> Path:
    """Path of the marker that flags ``csv_path`` as synthetic."""
    return Path(csv_path).with_suffix(Path(csv_path).suffix + SYNTHETIC_MARKER_SUFFIX)


def is_synthetic_csv(csv_path: Path) -> bool:
    """True when a synthetic marker sits beside ``csv_path``."""
    return synthetic_marker_path(csv_path).exists()


# Columns that use "No internet service" / "No phone service" as a third level.
_NO_INTERNET = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def sha256(path: Path) -> str:
    """Return the hex sha256 digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_raw(dest: Path | None = None, url: str = config.TELCO_URL, force: bool = False) -> Path:
    """Download the raw Telco CSV to ``dest``.

    Returns the path to the downloaded file. An existing file is reused
    unless ``force`` is set. The sha256 is checked against the digest
    recorded in :mod:`churnscope.config`; a mismatch is logged as a
    warning rather than raised, because upstream may legitimately update
    the file and we would rather surface drift than hard-fail a pipeline.
    """
    dest = Path(dest) if dest is not None else config.RAW_CSV
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        logger.info("Raw dataset already present at %s", dest)
    else:
        logger.info("Downloading %s -> %s", url, dest)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
            tmp.write_bytes(response.read())
        tmp.replace(dest)

    actual = sha256(dest)
    if actual != config.TELCO_SHA256:
        logger.warning(
            "sha256 mismatch for %s: expected %s, got %s (upstream may have changed)",
            dest,
            config.TELCO_SHA256,
            actual,
        )
    return dest


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the raw CSV exactly as published, with no type coercion."""
    path = Path(path) if path is not None else config.RAW_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python -m churnscope.data fetch` first, "
            "or use make_synthetic() if the dataset is unreachable."
        )
    frame = pd.read_csv(path, dtype=str)
    frame.attrs["source_path"] = str(path)
    frame.attrs["synthetic"] = is_synthetic_csv(path)
    return frame


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw Telco frame into a modelling-ready frame.

    Steps, each one a known quirk of this dataset:

    1. ``TotalCharges`` ships as a string and is blank for the 11
       customers with ``tenure == 0`` (they have not been billed yet).
       It is coerced to numeric and those blanks become 0.0.
    2. ``tenure``, ``MonthlyCharges`` and ``SeniorCitizen`` are coerced
       to numeric (``SeniorCitizen`` is already 0/1).
    3. The ``Churn`` Yes/No target becomes an integer ``churn`` column.
    4. ``customerID`` is dropped — it is an identifier, not a feature.
    5. Categorical columns are stripped of stray whitespace.
    """
    df = raw.copy()

    missing = [c for c in [*config.FEATURES, config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"raw frame is missing expected columns: {missing}")

    for column in config.NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column].astype(str).str.strip(), errors="coerce")

    # Only tenure-0 customers should have a blank TotalCharges.
    blank_total = df["TotalCharges"].isna()
    if blank_total.any():
        offenders = df.loc[blank_total & (df["tenure"] != 0)]
        if len(offenders):
            logger.warning("%d rows have a blank TotalCharges but non-zero tenure", len(offenders))
        df.loc[blank_total, "TotalCharges"] = 0.0

    for column in config.CATEGORICAL_FEATURES:
        df[column] = df[column].astype(str).str.strip()

    target = df[config.TARGET].astype(str).str.strip().str.lower()
    unknown = sorted(set(target) - {"yes", "no"})
    if unknown:
        raise ValueError(f"unexpected values in {config.TARGET}: {unknown}")
    df["churn"] = (target == "yes").astype(int)

    df = df.drop(columns=[config.TARGET])
    if config.ID_COLUMN in df.columns:
        df = df.drop(columns=[config.ID_COLUMN])

    if df[config.NUMERIC_FEATURES].isna().any().any():
        bad = df[config.NUMERIC_FEATURES].isna().sum()
        raise ValueError(f"numeric columns still contain NaN after cleaning:\n{bad}")

    out = df.reset_index(drop=True)
    # Carry provenance forward explicitly — pandas propagates ``attrs``
    # through some operations and not others, and a silently dropped
    # "synthetic" flag is exactly the failure this guards against.
    out.attrs["synthetic"] = bool(raw.attrs.get("synthetic", False))
    if "source_path" in raw.attrs:
        out.attrs["source_path"] = raw.attrs["source_path"]
    return out


def load_clean(path: Path | None = None, cache: bool = True) -> pd.DataFrame:
    """Fetch (if needed), clean, and optionally cache the dataset."""
    if path is None and not config.RAW_CSV.exists():
        fetch_raw()
    df = clean(load_raw(path))
    if cache and path is None:
        config.PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.PROCESSED_CSV, index=False)
        logger.info("Wrote %s (%d rows)", config.PROCESSED_CSV, len(df))
    return df


def make_synthetic(n: int = 2000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Generate a synthetic frame with the same schema as the raw CSV.

    This is a fallback for environments where the real dataset is not
    reachable. Churn probability is driven by a deliberately simple
    logistic model over contract type, tenure, monthly charges and
    tech support, so the data has *some* learnable signal — but the
    effect sizes are invented and must never be presented as findings
    about real customers.
    """
    rng = np.random.default_rng(seed)
    # Tagged here as well as via the sidecar marker, so an in-memory frame
    # that never touches disk is still labelled.

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    tenure = rng.integers(0, 73, n)
    monthly = np.round(rng.uniform(18.0, 119.0, n), 2)
    phone = rng.choice(["Yes", "No"], n, p=[0.9, 0.1])
    tech_support = np.where(
        internet == "No", "No internet service", rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
    )

    logit = (
        -1.4
        + 1.3 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        - 0.035 * tenure
        + 0.012 * (monthly - 65.0)
        + 0.6 * (tech_support == "No")
    )
    churn = rng.random(n) < 1.0 / (1.0 + np.exp(-logit))

    def service(mask_no: np.ndarray, label: str) -> np.ndarray:
        return np.where(mask_no, label, rng.choice(["Yes", "No"], n, p=[0.45, 0.55]))

    no_internet = internet == "No"
    frame = pd.DataFrame(
        {
            "customerID": [f"SYN-{i:05d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "SeniorCitizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
            "Partner": rng.choice(["Yes", "No"], n, p=[0.48, 0.52]),
            "Dependents": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(
                phone == "No", "No phone service", rng.choice(["Yes", "No"], n)
            ),
            "InternetService": internet,
            "OnlineSecurity": service(no_internet, "No internet service"),
            "OnlineBackup": service(no_internet, "No internet service"),
            "DeviceProtection": service(no_internet, "No internet service"),
            "TechSupport": tech_support,
            "StreamingTV": service(no_internet, "No internet service"),
            "StreamingMovies": service(no_internet, "No internet service"),
            "Contract": contract,
            "PaperlessBilling": rng.choice(["Yes", "No"], n, p=[0.59, 0.41]),
            "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                n,
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": np.round(monthly * tenure, 2),
            "Churn": np.where(churn, "Yes", "No"),
        }
    )
    # Reproduce the real dataset's blank-TotalCharges quirk for tenure 0.
    # The column is held as object so the blank can coexist with the numbers,
    # exactly as it arrives when the published CSV is read.
    frame["TotalCharges"] = frame["TotalCharges"].astype(object)
    frame.loc[frame["tenure"] == 0, "TotalCharges"] = " "
    frame.attrs["synthetic"] = True
    return frame


def save_synthetic(
    path: Path,
    n: int = 2000,
    seed: int = config.RANDOM_STATE,
) -> Path:
    """Write a synthetic CSV plus the marker that identifies it as such.

    Always use this instead of ``make_synthetic(...).to_csv(...)``: the CSV
    alone is indistinguishable from the real dataset, and the marker is what
    stops synthetic numbers being reported as findings about real customers.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = make_synthetic(n=n, seed=seed)
    frame.to_csv(path, index=False)
    synthetic_marker_path(path).write_text(
        json.dumps(
            {
                "synthetic": True,
                "generator": "churnscope.data.make_synthetic",
                "rows": int(n),
                "seed": int(seed),
                "warning": "Effect sizes are invented. Never report these as "
                "results about real customers.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChurnScope dataset utilities")
    parser.add_argument("command", choices=["fetch", "clean", "synthetic"])
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--rows", type=int, default=2000, help="rows for `synthetic`")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.command == "fetch":
        path = fetch_raw(force=args.force)
        print(f"raw dataset: {path} ({path.stat().st_size} bytes)")
    elif args.command == "clean":
        df = load_clean()
        rate = df["churn"].mean()
        print(f"clean dataset: {config.PROCESSED_CSV} rows={len(df)} churn_rate={rate:.4f}")
    else:
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        out = save_synthetic(config.RAW_DIR / "telco_synthetic.csv", n=args.rows)
        print(f"synthetic dataset: {out} rows={args.rows}")
        print(f"marker: {synthetic_marker_path(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
