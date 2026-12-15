"""Exploratory data analysis for ChurnScope.

Run as a script rather than a notebook so the figures and the summary
statistics are reproducible in CI and reviewable in a diff:

    python -m churnscope.eda

Writes:
    reports/figures/*.png       six figures
    reports/eda_summary.json    every number quoted in reports/EDA.md

Every statistic in ``reports/EDA.md`` is read back out of that JSON, so
the prose and the data cannot drift apart silently.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display in CI or the sandbox

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from churnscope import config, features  # noqa: E402

logger = logging.getLogger(__name__)

PALETTE = {"stay": "#4C78A8", "churn": "#E45756", "grid": "#D8DEE9"}

# Categorical drivers worth a figure, in the order they are discussed.
RATE_COLUMNS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling",
    "Dependents",
    "Partner",
    "SeniorCitizen",
    "gender",
    "PhoneService",
    "MultipleLines",
]


def churn_rate_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate and group size for each level of ``column``, descending."""
    table = df.groupby(column, observed=True)["churn"].agg(rate="mean", n="size")
    return table.sort_values("rate", ascending=False)


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _rate_barh(df: pd.DataFrame, column: str, ax: plt.Axes, baseline: float) -> None:
    table = churn_rate_table(df, column)
    labels = [f"{idx}  (n={int(row.n):,})" for idx, row in table.iterrows()]
    ax.barh(labels, table["rate"], color=PALETTE["churn"], height=0.6)
    ax.axvline(baseline, color="#444444", linestyle="--", linewidth=1)
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.6, table["rate"].max() * 1.15))
    ax.set_xlabel("churn rate")
    ax.set_title(column, loc="left", fontweight="bold")
    for y, rate in enumerate(table["rate"]):
        ax.text(rate + 0.01, y, f"{rate:.1%}", va="center", fontsize=8)
    _style(ax)


def figure_categorical_drivers(df: pd.DataFrame, out_dir: Path, baseline: float) -> Path:
    """Six-panel grid of churn rate by the strongest categorical drivers."""
    columns = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
        "OnlineSecurity",
        "PaperlessBilling",
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for ax, column in zip(axes.ravel(), columns, strict=True):
        _rate_barh(df, column, ax, baseline)
    fig.suptitle(
        f"Churn rate by service and contract attributes (baseline {baseline:.1%}, dashed)",
        fontweight="bold",
    )
    fig.tight_layout()
    path = out_dir / "churn_by_category.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_demographics(df: pd.DataFrame, out_dir: Path, baseline: float) -> Path:
    """Demographic attributes, including the ones that turn out not to matter."""
    columns = ["SeniorCitizen", "Partner", "Dependents", "gender"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, column in zip(axes.ravel(), columns, strict=True):
        _rate_barh(df, column, ax, baseline)
    fig.suptitle(f"Churn rate by demographics (baseline {baseline:.1%}, dashed)", fontweight="bold")
    fig.tight_layout()
    path = out_dir / "churn_by_demographics.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_tenure(df: pd.DataFrame, out_dir: Path, baseline: float) -> Path:
    """Tenure: the churn curve against the mass of customers behind it."""
    fig, (ax_rate, ax_hist) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    monthly = df.groupby("tenure", observed=True)["churn"].agg(["mean", "size"])
    ax_rate.plot(monthly.index, monthly["mean"], color=PALETTE["churn"], linewidth=1.8)
    ax_rate.axhline(baseline, color="#444444", linestyle="--", linewidth=1)
    ax_rate.set_ylabel("churn rate")
    ax_rate.set_title(
        "Churn falls steeply over the first year, then flattens", loc="left", fontweight="bold"
    )
    ax_rate.spines[["top", "right"]].set_visible(False)
    ax_rate.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax_rate.set_axisbelow(True)

    for label, colour in (("stay", PALETTE["stay"]), ("churn", PALETTE["churn"])):
        subset = df.loc[df["churn"] == (label == "churn"), "tenure"]
        ax_hist.hist(subset, bins=36, alpha=0.65, label=label, color=colour)
    ax_hist.set_xlabel("tenure (months)")
    ax_hist.set_ylabel("customers")
    ax_hist.legend(frameon=False)
    ax_hist.spines[["top", "right"]].set_visible(False)
    ax_hist.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax_hist.set_axisbelow(True)

    fig.tight_layout()
    path = out_dir / "tenure_profile.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_charges(df: pd.DataFrame, out_dir: Path) -> Path:
    """Monthly and total charges split by outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, column in zip(axes, ["MonthlyCharges", "TotalCharges"], strict=True):
        for label, colour in (("stay", PALETTE["stay"]), ("churn", PALETTE["churn"])):
            subset = df.loc[df["churn"] == (label == "churn"), column]
            ax.hist(subset, bins=36, alpha=0.65, label=label, color=colour, density=True)
        ax.set_xlabel(column)
        ax.set_ylabel("density")
        ax.legend(frameon=False)
        ax.set_title(column, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Charge distributions by outcome", fontweight="bold")
    fig.tight_layout()
    path = out_dir / "charges_by_outcome.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_correlation(df: pd.DataFrame, out_dir: Path) -> Path:
    """Correlation among the numeric columns, including the engineered ones."""
    columns = [c for c in features.MODEL_NUMERIC_FEATURES if c in df.columns] + ["churn"]
    corr = df[columns].corr()

    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            value = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.55 else "#222222",
            )
    fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_title("Numeric feature correlation", loc="left", fontweight="bold")
    fig.tight_layout()
    path = out_dir / "correlation_matrix.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_engineered(df: pd.DataFrame, out_dir: Path, baseline: float) -> Path:
    """Churn rate across the engineered categorical flags."""
    columns = features.ENGINEERED_CATEGORICAL
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, column in zip(axes.ravel(), columns, strict=True):
        _rate_barh(df, column, ax, baseline)
    fig.suptitle(
        f"Churn rate across engineered flags (baseline {baseline:.1%}, dashed)",
        fontweight="bold",
    )
    fig.tight_layout()
    path = out_dir / "engineered_flags.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def summarise(df: pd.DataFrame) -> dict:
    """Collect every statistic quoted in reports/EDA.md into one dict."""
    baseline = float(df["churn"].mean())
    numeric = [c for c in features.MODEL_NUMERIC_FEATURES if c in df.columns]

    rates = {
        column: {
            str(level): {"rate": round(float(row["rate"]), 4), "n": int(row["n"])}
            for level, row in churn_rate_table(df, column).iterrows()
        }
        for column in RATE_COLUMNS + features.ENGINEERED_CATEGORICAL
    }

    by_outcome = df.groupby("churn")[numeric].mean().round(4)
    correlations = df[numeric].corrwith(df["churn"]).round(4)

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "churn_rate": round(baseline, 4),
        "churn_count": int(df["churn"].sum()),
        "class_balance": {
            "stay": int((df["churn"] == 0).sum()),
            "churn": int((df["churn"] == 1).sum()),
        },
        "numeric_means_by_outcome": {
            "stay": by_outcome.loc[0].to_dict(),
            "churn": by_outcome.loc[1].to_dict(),
        },
        "numeric_correlation_with_churn": correlations.to_dict(),
        "tenure_total_charges_correlation": round(float(df["tenure"].corr(df["TotalCharges"])), 4),
        "churn_rate_by": rates,
    }


def run(
    raw_csv: str | None = None,
    out_dir: Path | None = None,
    summary_path: Path | None = None,
) -> dict:
    """Produce every figure and the summary JSON. Returns the summary."""
    from churnscope import data

    frame = features.add_engineered_features(data.clean(data.load_raw(raw_csv)))

    figures_dir = Path(out_dir) if out_dir is not None else config.FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    baseline = float(frame["churn"].mean())

    produced = [
        figure_categorical_drivers(frame, figures_dir, baseline),
        figure_demographics(frame, figures_dir, baseline),
        figure_tenure(frame, figures_dir, baseline),
        figure_charges(frame, figures_dir),
        figure_correlation(frame, figures_dir),
        figure_engineered(frame, figures_dir, baseline),
    ]
    for path in produced:
        logger.info("wrote %s", path)

    summary = summarise(frame)
    summary_path = (
        Path(summary_path) if summary_path is not None else config.REPORTS_DIR / "eda_summary.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    logger.info("wrote %s", summary_path)
    return summary


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChurnScope exploratory analysis")
    parser.add_argument("--csv", default=None, help="raw CSV to read (default: configured path)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = run(args.csv)
    print(
        f"rows={summary['rows']} churn_rate={summary['churn_rate']:.4f} "
        f"figures -> {config.FIGURES_DIR}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
