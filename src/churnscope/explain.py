"""SHAP explainability for the selected ChurnScope model.

Day 3 picked a model and reported how well it ranks customers. This module
answers the next question: *why* does it score a given customer the way it
does, and what is it keying on across the whole holdout slice?

What it does
------------
1. Rebuilds the exact day-3 split (same ``random_state`` and holdout
   fraction) and refits the model named in ``reports/metrics.json`` on the
   training 80%. It then recomputes the holdout ROC-AUC and records it next
   to the figure day 3 published, so a reader can see whether this run
   reproduced that model or merely something close to it. Nothing here is
   allowed to quietly re-select a different model.
2. Computes SHAP values for every held-out customer against the *encoded*
   matrix (the 65 columns the estimator actually sees).
3. Folds those 65 columns back onto the 30 model features, because
   ``Contract_Month-to-month`` and ``Contract_Two year`` are two halves of
   one question and are far more useful reported together.
4. Writes ``reports/shap_summary.json`` (every number quoted by
   ``reports/EXPLAINABILITY.md`` comes from there, same no-drift rule as
   ``EDA.md`` and ``MODELS.md``), four figures, and per-customer
   breakdowns for four interesting holdout cases.

Units
-----
The selected model is a logistic regression, so SHAP values here are in
**log-odds**, and they are exactly additive: the base value plus a
customer's contributions equals the model's logit for that customer. The
test suite asserts that identity rather than trusting it. A tree model
would be explained with :class:`shap.TreeExplainer` on the same encoded
matrix; the dispatch in :func:`build_explainer` handles both.

A note on correlated features
-----------------------------
SHAP splits credit between correlated columns rather than picking one, and
this feature set is deliberately redundant — ``is_fiber`` restates part of
``InternetService``, ``is_month_to_month`` restates part of ``Contract``,
``avg_monthly_spend`` tracks ``MonthlyCharges``. So a single feature's
attribution here is a share of a jointly-held signal, not that feature's
standalone worth. ``charge_delta`` is carried as a deliberate null control
(EDA measured it at r=+0.002 against churn); whatever SHAP assigns it is
the floor that "a feature that means nothing" earns on this data.

Command line
------------
    python -m churnscope.explain             # full run, writes json + figures
    python -m churnscope.explain --no-save   # compute and print only
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churnscope import config, features, train

logger = logging.getLogger(__name__)

SUMMARY_FILENAME = "shap_summary.json"

# How many customers the beeswarm/importance figures summarise. The whole
# holdout is used for a linear model (it is exact and instant); the cap
# exists so a tree model on a larger dataset stays tractable.
MAX_EXPLAIN_ROWS = 2000

# How many background rows a non-linear explainer samples from train.
BACKGROUND_ROWS = 200

TOP_N = 15

# Reproduction tolerance against the holdout ROC-AUC day 3 published. A
# different scikit-learn build can shift the last digit of a converged
# logistic fit; anything beyond this is a real difference and is reported
# as one instead of being smoothed over.
REPRODUCTION_TOLERANCE = 0.005


# --------------------------------------------------------------------------
# encoded column -> source feature
# --------------------------------------------------------------------------
def source_feature(encoded_name: str, numeric: list[str], categorical: list[str]) -> str:
    """Map one encoded column back to the model feature it came from.

    ``verbose_feature_names_out=False`` means numerics keep their own name
    and one-hot columns are ``f"{column}_{level}"``. The longest matching
    categorical prefix wins, which is what keeps ``tenure_bucket_0-6`` from
    being filed under ``tenure`` and ``is_month_to_month_Yes`` from being
    filed under a shorter neighbour.
    """
    if encoded_name in numeric:
        return encoded_name
    matches = [c for c in categorical if encoded_name.startswith(f"{c}_")]
    if matches:
        return max(matches, key=len)
    if encoded_name in categorical:
        return encoded_name
    raise ValueError(f"cannot map encoded column {encoded_name!r} to a source feature")


def map_encoded_columns(
    encoded_names: list[str],
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
) -> list[str]:
    """Source feature for every encoded column, in order."""
    numeric = list(features.MODEL_NUMERIC_FEATURES if numeric is None else numeric)
    categorical = list(features.MODEL_CATEGORICAL_FEATURES if categorical is None else categorical)
    return [source_feature(name, numeric, categorical) for name in encoded_names]


def aggregate_by_source(
    shap_values: np.ndarray,
    encoded_names: list[str],
    **kwargs: Any,
) -> pd.DataFrame:
    """Fold encoded-column attributions onto their source features.

    Returns one row per source feature with:

    ``mean_abs_shap``
        Mean over customers of the *summed* absolute contribution of that
        feature's columns. Summing inside a customer before taking the
        absolute value is the right order: a one-hot block contributes once
        per customer, through whichever level is active.
    ``mean_shap``
        The signed average over customers. For a linear model this is close
        to zero *by construction* — contributions are measured against the
        background mean, so pushes up and down cancel across the population.
        It is reported for completeness and is NOT a direction: read
        :func:`level_effects` for which way a feature actually pushes.
    """
    sources = map_encoded_columns(encoded_names, **kwargs)
    frame = pd.DataFrame(shap_values, columns=pd.Index(range(len(encoded_names))))
    groups: dict[str, list[int]] = {}
    for index, source in enumerate(sources):
        groups.setdefault(source, []).append(index)

    rows = []
    for source, indices in groups.items():
        per_customer = frame.iloc[:, indices].to_numpy().sum(axis=1)
        rows.append(
            {
                "feature": source,
                "encoded_columns": len(indices),
                "mean_abs_shap": float(np.abs(per_customer).mean()),
                "mean_shap": float(per_customer.mean()),
                "max_abs_shap": float(np.abs(per_customer).max()),
            }
        )
    out = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    return out


def level_effects(
    shap_values: np.ndarray,
    encoded_matrix: np.ndarray,
    encoded_names: list[str],
    numeric: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Which way each encoded column pushes, conditioned on its value.

    ``mean_abs_shap`` says how much a column matters; it cannot say which
    direction it points, because the population average of a contribution is
    ~0 by construction. The directional question has to be asked
    conditionally, and the condition differs by column type:

    * one-hot column — the mean contribution over the customers for whom
      that level is actually active. "Customers on a month-to-month contract
      get +X log-odds from Contract" is a statement a reader can use.
    * numeric column — the mean contribution in the bottom and the top
      quartile of that feature, which gives the sign and the span without
      assuming the relationship is monotone.

    The encoded matrix is standardised for numerics and 0/1 for one-hot
    columns, so a one-hot column is detected by its value set rather than by
    reparsing its name.
    """
    numeric = list(features.MODEL_NUMERIC_FEATURES if numeric is None else numeric)
    out: list[dict[str, Any]] = []

    for index, name in enumerate(encoded_names):
        column = encoded_matrix[:, index]
        contribution = shap_values[:, index]

        if name in numeric:
            low = column <= np.quantile(column, 0.25)
            high = column >= np.quantile(column, 0.75)
            out.append(
                {
                    "column": name,
                    "type": "numeric",
                    "mean_abs_shap": round(float(np.abs(contribution).mean()), 5),
                    "mean_shap_low_quartile": round(float(contribution[low].mean()), 4),
                    "mean_shap_high_quartile": round(float(contribution[high].mean()), 4),
                    "high_value_direction": (
                        "toward churn" if contribution[high].mean() > 0 else "toward staying"
                    ),
                }
            )
            continue

        active = column > 0.5
        n_active = int(active.sum())
        if n_active == 0:
            continue
        mean_active = float(contribution[active].mean())
        out.append(
            {
                "column": name,
                "type": "one_hot",
                "customers_with_level": n_active,
                "share_with_level": round(n_active / len(column), 4),
                "mean_abs_shap": round(float(np.abs(contribution).mean()), 5),
                "mean_shap_when_active": round(mean_active, 4),
                "direction_when_active": ("toward churn" if mean_active > 0 else "toward staying"),
            }
        )

    return sorted(out, key=lambda d: d["mean_abs_shap"], reverse=True)


# Columns that are two names for one fact. The feature set was built that
# way on purpose (a linear model benefits from the explicit flag), and the
# cost is that SHAP has to divide one signal between them. Measuring that
# division is better than warning about it in prose, so each group is
# re-summed per customer below and reported as the single driver it is.
REDUNDANT_GROUPS: dict[str, list[str]] = {
    "fiber_internet": ["InternetService_Fiber optic", "is_fiber_Yes"],
    "month_to_month_contract": ["Contract_Month-to-month", "is_month_to_month_Yes"],
    "no_internet": ["InternetService_No", "has_internet_No"],
    "new_customer": ["tenure_bucket_0-6", "is_new_customer_Yes"],
}

# Every column that carries price information. Their individual signs are
# not readable on their own precisely because they share the signal; the
# net of the block is.
PRICE_COLUMNS = [
    "MonthlyCharges",
    "avg_monthly_spend",
    "TotalCharges",
    "monthly_per_service",
    "charge_delta",
]


def group_effects(
    shap_values: np.ndarray,
    encoded_matrix: np.ndarray,
    encoded_names: list[str],
    X_explain: pd.DataFrame,
) -> dict[str, Any]:
    """Re-sum deliberately redundant columns and report the net effect.

    Two questions this answers that per-column numbers cannot:

    1. Did SHAP split a duplicated signal evenly? If two columns encode the
       same fact, a correct attribution gives them equal shares, and the
       pair's *sum* is the effect a reader should quote.
    2. Which way does price point, net of everything? The individual price
       coefficients are not interpretable on their own — they are tangled
       with the fiber flags, which are themselves a price proxy — so the
       block has to be summed before its direction means anything.
    """
    index_of = {name: i for i, name in enumerate(encoded_names)}
    out: dict[str, Any] = {"redundant_pairs": [], "price_block": None}

    for label, columns in REDUNDANT_GROUPS.items():
        present = [c for c in columns if c in index_of]
        if len(present) < 2:
            continue
        indices = [index_of[c] for c in present]
        per_customer = shap_values[:, indices].sum(axis=1)
        active = encoded_matrix[:, indices[0]] > 0.5
        if not active.any():
            continue
        shares = [float(np.abs(shap_values[:, i]).mean()) for i in indices]
        out["redundant_pairs"].append(
            {
                "group": label,
                "columns": present,
                "per_column_mean_abs_shap": [round(v, 5) for v in shares],
                "evenly_split": bool(np.ptp(shares) < 1e-6),
                "customers_with_level": int(active.sum()),
                "combined_mean_shap_when_active": round(float(per_customer[active].mean()), 4),
                "direction_when_active": (
                    "toward churn" if per_customer[active].mean() > 0 else "toward staying"
                ),
            }
        )

    price_present = [c for c in PRICE_COLUMNS if c in index_of]
    if price_present and "MonthlyCharges" in X_explain.columns:
        indices = [index_of[c] for c in price_present]
        per_customer = shap_values[:, indices].sum(axis=1)
        charges = X_explain["MonthlyCharges"].to_numpy(dtype=float)
        low = charges <= np.quantile(charges, 0.25)
        high = charges >= np.quantile(charges, 0.75)
        out["price_block"] = {
            "columns": price_present,
            "question": "Net of every price column, which way does a high bill push?",
            "mean_shap_cheapest_quartile": round(float(per_customer[low].mean()), 4),
            "mean_shap_priciest_quartile": round(float(per_customer[high].mean()), 4),
            "priciest_quartile_direction": (
                "toward churn" if per_customer[high].mean() > 0 else "toward staying"
            ),
            "mean_monthly_charges_cheapest_quartile": round(float(charges[low].mean()), 2),
            "mean_monthly_charges_priciest_quartile": round(float(charges[high].mean()), 2),
        }

    return out


def price_paradox_check(frame: pd.DataFrame, quartiles: int = 4) -> dict[str, Any]:
    """Test the model's price sign against the raw data.

    SHAP says that, net of everything, a *high* bill pushes a customer
    toward staying — the opposite of the marginal relationship the EDA
    measured (churners average a higher MonthlyCharges than stayers). One
    of those two is misleading, and which one is an empirical question, not
    a matter of trusting the model.

    The answer is a Simpson's paradox and this function measures it:
    churn rate by MonthlyCharges quartile across everyone, then the same
    breakdown computed *within* each InternetService tier. If the sign
    flips once the tier is held fixed, the model's conditional direction is
    the correct one and the marginal correlation is confounded — fiber
    customers both pay the most and churn the most, so price looks
    dangerous until you know who is on fiber.

    Nothing here touches the model; it reads the labelled data directly, so
    it is an independent check rather than the model grading itself.
    """
    out: dict[str, Any] = {
        "question": "Does a higher bill really mean more churn, once the "
        "internet tier is held fixed?",
        "marginal": {
            "mean_monthly_charges_churned": round(
                float(frame.loc[frame["churn"] == 1, "MonthlyCharges"].mean()), 2
            ),
            "mean_monthly_charges_stayed": round(
                float(frame.loc[frame["churn"] == 0, "MonthlyCharges"].mean()), 2
            ),
        },
        "by_charge_quartile": {},
    }

    def _breakdown(sub: pd.DataFrame) -> list[dict[str, Any]] | None:
        if len(sub) < 4 * quartiles:
            return None
        buckets = pd.qcut(sub["MonthlyCharges"], quartiles, labels=False, duplicates="drop")
        rows = []
        for level in sorted(pd.unique(buckets.dropna())):
            part = sub[buckets == level]
            rows.append(
                {
                    "quartile": int(level) + 1,
                    "customers": int(len(part)),
                    "mean_monthly_charges": round(float(part["MonthlyCharges"].mean()), 2),
                    "churn_rate": round(float(part["churn"].mean()), 4),
                }
            )
        return rows

    overall = _breakdown(frame)
    out["by_charge_quartile"]["all_customers"] = overall

    within: dict[str, Any] = {}
    for tier, sub in frame.groupby("InternetService", observed=True):
        rows = _breakdown(sub)
        if rows:
            within[str(tier)] = rows
    out["by_charge_quartile"]["within_internet_tier"] = within

    def _trend(rows: list[dict[str, Any]] | None) -> float | None:
        if not rows:
            return None
        return round(rows[-1]["churn_rate"] - rows[0]["churn_rate"], 4)

    out["top_minus_bottom_quartile_churn_rate"] = {
        "all_customers": _trend(overall),
        **{tier: _trend(rows) for tier, rows in within.items()},
    }
    tier_trends = [
        v
        for k, v in out["top_minus_bottom_quartile_churn_rate"].items()
        if k != "all_customers" and v is not None
    ]
    out["verdict"] = {
        "marginal_direction": (
            "churn rises with price"
            if (overall and _trend(overall) is not None and _trend(overall) > 0)
            else "churn falls with price"
        ),
        "conditional_direction": (
            "churn falls with price in every internet tier"
            if tier_trends and all(t < 0 for t in tier_trends)
            else "mixed across internet tiers"
        ),
        "sign_reverses_within_tier": bool(
            overall
            and _trend(overall) is not None
            and _trend(overall) > 0
            and tier_trends
            and all(t < 0 for t in tier_trends)
        ),
    }
    return out


# --------------------------------------------------------------------------
# model reconstruction
# --------------------------------------------------------------------------
def load_model_spec(metrics_path: Any = None) -> dict[str, Any]:
    """Read the selected model's name, threshold and holdout score.

    Day 3's ``reports/metrics.json`` is the authority on which model was
    chosen. This module refits it; it never re-runs the selection.
    """
    path = config.REPORTS_DIR / train.METRICS_FILENAME if metrics_path is None else metrics_path
    report = json.loads(open(path, encoding="utf-8").read())
    selected = report["selected_model"]
    return {
        "name": selected["name"],
        "threshold": float(selected["operating_threshold"]),
        "reported_holdout_roc_auc": float(selected["holdout"]["roc_auc"]),
        "reported_environment": report.get("environment", {}),
        "synthetic_training_data": bool(report.get("data", {}).get("synthetic", False)),
    }


def split_like_day3(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Reproduce the day-3 holdout split exactly."""
    X, y = features.build_feature_frame(frame)
    return train_test_split(
        X,
        y,
        test_size=train.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )


def fit_selected_model(name: str, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Refit the named day-3 candidate on the training split."""
    candidates = {c.name: c for c in train.candidate_models(include_xgboost=True)}
    if name not in candidates:
        raise ValueError(f"model {name!r} is not among the day-3 candidates: {sorted(candidates)}")
    pipeline = train.make_pipeline(sklearn.clone(candidates[name].estimator))
    pipeline.fit(X_train, y_train)
    return pipeline


# --------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------
def build_explainer(
    model: Any, background: np.ndarray, feature_names: list[str]
) -> tuple[Any, str]:
    """Pick the explainer that matches the estimator.

    Linear and tree models both have exact, fast SHAP algorithms; anything
    else falls back to the sampling explainer, which is approximate and
    slow but at least honest about being general.
    """
    import shap

    if hasattr(model, "coef_"):
        # An explicit masker: shap's default Independent masker caps itself at
        # 100 rows and silently subsamples a larger background, which would
        # make the base value depend on how many rows were passed in.
        masker = shap.maskers.Independent(background, max_samples=len(background))
        return shap.LinearExplainer(model, masker, feature_names=feature_names), "linear"
    if hasattr(model, "feature_importances_"):
        return shap.TreeExplainer(model, feature_names=feature_names), "tree"
    return (
        shap.Explainer(model.predict_proba, background, feature_names=feature_names),
        "sampling",
    )


def _positive_class_values(values: np.ndarray, base: Any) -> tuple[np.ndarray, float]:
    """Normalise shap output to (n_rows, n_features) for the churn class."""
    values = np.asarray(values)
    if values.ndim == 3:
        # (rows, features, classes) — keep the positive class.
        values = values[:, :, -1]
    base_array = np.asarray(base, dtype=float).ravel()
    base_value = float(base_array[-1] if base_array.size > 1 else base_array[0])
    return values, base_value


def compute_shap(
    pipeline: Pipeline,
    X_explain: pd.DataFrame,
    X_background: pd.DataFrame,
) -> dict[str, Any]:
    """SHAP values for ``X_explain`` under the fitted pipeline.

    The preprocessor is applied first and the estimator is explained on the
    encoded matrix, so attributions line up with the columns the model
    actually has coefficients for.
    """
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    encoded_names = list(preprocess.get_feature_names_out())

    encoded_explain = np.asarray(preprocess.transform(X_explain), dtype=float)
    encoded_background = np.asarray(preprocess.transform(X_background), dtype=float)

    explainer, kind = build_explainer(model, encoded_background, encoded_names)
    explanation = explainer(encoded_explain)
    values, base_value = _positive_class_values(explanation.values, explanation.base_values)

    return {
        "kind": kind,
        "values": values,
        "base_value": base_value,
        "encoded_names": encoded_names,
        "encoded_matrix": encoded_explain,
    }


def additivity_error(
    pipeline: Pipeline,
    shap_result: dict[str, Any],
    X_explain: pd.DataFrame,
) -> float:
    """Largest gap between base + sum(shap) and the model's own logit.

    For a linear or tree explainer this should be numerically zero. It is
    the one check that proves the attributions describe *this* model rather
    than a plausible-looking approximation of it, so it is computed on
    every run and written into the summary.
    """
    model = pipeline.named_steps["model"]
    reconstructed = shap_result["base_value"] + shap_result["values"].sum(axis=1)
    if hasattr(model, "decision_function"):
        actual = np.asarray(model.decision_function(shap_result["encoded_matrix"]), dtype=float)
    else:
        proba = np.asarray(model.predict_proba(shap_result["encoded_matrix"]), dtype=float)[:, 1]
        clipped = np.clip(proba, 1e-12, 1 - 1e-12)
        actual = np.log(clipped / (1 - clipped))
    return float(np.max(np.abs(reconstructed - actual)))


def case_breakdown(
    shap_result: dict[str, Any],
    X_explain: pd.DataFrame,
    row: int,
    probability: float,
    actual: int,
    label: str,
    top: int = 6,
) -> dict[str, Any]:
    """Top positive and negative drivers for one customer."""
    values = shap_result["values"][row]
    sources = map_encoded_columns(shap_result["encoded_names"])
    per_source: dict[str, float] = {}
    for index, source in enumerate(sources):
        per_source[source] = per_source.get(source, 0.0) + float(values[index])

    ranked = sorted(per_source.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    original = X_explain.iloc[row]
    return {
        "label": label,
        "predicted_probability": round(float(probability), 4),
        "actual_churn": int(actual),
        "base_log_odds": round(shap_result["base_value"], 4),
        "total_log_odds": round(
            shap_result["base_value"] + float(values.sum()),
            4,
        ),
        "drivers": [
            {
                "feature": name,
                "value": _render_value(original.get(name)),
                "shap_log_odds": round(contribution, 4),
                "direction": "toward churn" if contribution > 0 else "toward staying",
            }
            for name, contribution in ranked
        ],
    }


def _render_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 4)
    return str(value)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def write_figures(
    shap_result: dict[str, Any],
    aggregated: pd.DataFrame,
    X_explain: pd.DataFrame,
    effects: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Render the explainability figures. Returns the filenames written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(config.FIGURES_DIR / name, dpi=120, bbox_inches="tight")
        plt.close("all")
        written.append(name)

    values = shap_result["values"]
    encoded_names = shap_result["encoded_names"]
    encoded_matrix = shap_result["encoded_matrix"]

    # 1. Aggregated importance, folded onto source features. This is the
    #    figure to read first: one bar per question the model asks.
    top = aggregated.head(TOP_N).iloc[::-1]
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["mean_abs_shap"], color="#34495e")
    plt.xlabel("mean |SHAP| (log-odds, summed within feature)")
    plt.title(
        f"Top {TOP_N} churn drivers, {len(X_explain)} held-out customers\n"
        "magnitude only — see shap_level_effects.png for direction"
    )
    _save("shap_feature_importance.png")

    # 1b. Direction, asked the only way it can be asked: conditioned on the
    #     feature's value. Magnitude and direction are separate figures on
    #     purpose, because conflating them is how "importance" charts end up
    #     implying a sign they never measured.
    if effects:
        one_hot = [e for e in effects if e["type"] == "one_hot"][:TOP_N]
        if one_hot:
            one_hot = one_hot[::-1]
            labels = [f"{e['column']}  (n={e['customers_with_level']})" for e in one_hot]
            magnitudes = [e["mean_shap_when_active"] for e in one_hot]
            plt.figure(figsize=(10, 7))
            plt.barh(
                labels,
                magnitudes,
                color=["#c0392b" if v > 0 else "#2471a3" for v in magnitudes],
            )
            plt.axvline(0, color="#333", linewidth=0.9)
            plt.xlabel("mean SHAP among customers who have this level (log-odds)")
            plt.title(
                "What each level does when it is active\n"
                "red = pushes toward churn, blue = toward staying"
            )
            _save("shap_level_effects.png")

    # 2. Beeswarm over encoded columns — keeps the per-customer spread that
    #    the bar chart averages away.
    explanation = shap.Explanation(
        values=values,
        base_values=np.full(values.shape[0], shap_result["base_value"]),
        data=encoded_matrix,
        feature_names=encoded_names,
    )
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=TOP_N, show=False)
    plt.title("Per-customer SHAP values (encoded columns)")
    _save("shap_beeswarm.png")

    # 3. Dependence on tenure — EDA found churn falls steeply and
    #    non-linearly with tenure, so this is where the model's shape is
    #    worth seeing rather than describing.
    if "tenure" in encoded_names:
        index = encoded_names.index("tenure")
        plt.figure(figsize=(7, 5))
        plt.scatter(
            X_explain["tenure"].to_numpy(),
            values[:, index],
            s=10,
            alpha=0.45,
            c="#1f6f8b",
        )
        plt.axhline(0, color="#888", linewidth=0.8)
        plt.xlabel("tenure (months)")
        plt.ylabel("SHAP value for tenure (log-odds)")
        plt.title("Tenure contribution per customer")
        _save("shap_dependence_tenure.png")

    # 4. Waterfall for the single highest-risk held-out customer.
    plt.figure()
    order = int(np.argmax(values.sum(axis=1)))
    shap.plots.waterfall(explanation[order], max_display=12, show=False)
    plt.title("Highest-risk held-out customer")
    _save("shap_waterfall_highest_risk.png")

    return written


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def run(csv: str | None = None, max_rows: int = MAX_EXPLAIN_ROWS) -> dict[str, Any]:
    """Compute SHAP for the selected model.

    Returns ``(summary, shap_result, aggregated, X_explain)`` — the summary
    dict that gets serialised, plus the raw pieces the figures need.
    """
    from churnscope import data

    spec = load_model_spec()
    frame = data.clean(data.load_raw(csv))
    X_train, X_test, y_train, y_test = split_like_day3(frame)
    pipeline = fit_selected_model(spec["name"], X_train, y_train)

    proba = train._predict_proba(pipeline, X_test)
    reproduced = round(float(roc_auc_score(y_test.to_numpy(), proba)), 4)
    drift = round(abs(reproduced - spec["reported_holdout_roc_auc"]), 4)
    logger.info(
        "holdout roc_auc: day3 reported %.4f, refit here %.4f (drift %.4f)",
        spec["reported_holdout_roc_auc"],
        reproduced,
        drift,
    )

    X_explain = (
        X_test
        if len(X_test) <= max_rows
        else X_test.sample(max_rows, random_state=config.RANDOM_STATE)
    )
    explain_proba = proba if X_explain is X_test else train._predict_proba(pipeline, X_explain)
    y_explain = y_test.loc[X_explain.index]

    background = (
        X_train
        if len(X_train) <= BACKGROUND_ROWS
        else X_train.sample(BACKGROUND_ROWS, random_state=config.RANDOM_STATE)
    )
    shap_result = compute_shap(pipeline, X_explain, background)
    aggregated = aggregate_by_source(shap_result["values"], shap_result["encoded_names"])
    effects = level_effects(
        shap_result["values"], shap_result["encoded_matrix"], shap_result["encoded_names"]
    )
    groups = group_effects(
        shap_result["values"],
        shap_result["encoded_matrix"],
        shap_result["encoded_names"],
        X_explain,
    )
    paradox = price_paradox_check(frame)
    max_additivity_error = additivity_error(pipeline, shap_result, X_explain)

    # Four cases worth showing: the model at its most and least certain,
    # and one mistake of each kind at the operating threshold. A report
    # that only shows wins is not an explanation.
    predicted = (explain_proba >= spec["threshold"]).astype(int)
    actual = y_explain.to_numpy()
    cases: list[dict[str, Any]] = []
    picks: list[tuple[str, np.ndarray]] = [
        ("highest predicted risk", np.argsort(explain_proba)[::-1][:1]),
        ("lowest predicted risk", np.argsort(explain_proba)[:1]),
        (
            "false positive (flagged, did not churn)",
            np.flatnonzero((predicted == 1) & (actual == 0))[:1],
        ),
        (
            "false negative (missed churner)",
            np.flatnonzero((predicted == 0) & (actual == 1))[:1],
        ),
    ]
    for label, rows in picks:
        if len(rows) == 0:
            continue
        row = int(rows[0])
        cases.append(
            case_breakdown(
                shap_result,
                X_explain,
                row=row,
                probability=float(explain_proba[row]),
                actual=int(actual[row]),
                label=label,
            )
        )

    encoded_rank = sorted(
        (
            {
                "feature": name,
                "mean_abs_shap": round(float(np.abs(shap_result["values"][:, i]).mean()), 5),
                "mean_shap": round(float(shap_result["values"][:, i].mean()), 5),
            }
            for i, name in enumerate(shap_result["encoded_names"])
        ),
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )[:TOP_N]

    summary: dict[str, Any] = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "shap": _shap_version(),
        },
        "model": {
            "name": spec["name"],
            "operating_threshold": spec["threshold"],
            "explainer": shap_result["kind"],
            "units": "log-odds",
            "base_log_odds": round(shap_result["base_value"], 4),
            "base_probability": round(
                float(1 / (1 + np.exp(-shap_result["base_value"]))),
                4,
            ),
        },
        "reproduction_check": {
            "description": "The day-3 model is refit here from the same split; if this "
            "score matches the published one, the attributions below describe the "
            "model that was actually reported on.",
            "day3_reported_holdout_roc_auc": spec["reported_holdout_roc_auc"],
            "refit_holdout_roc_auc": reproduced,
            "absolute_difference": drift,
            "tolerance": REPRODUCTION_TOLERANCE,
            "within_tolerance": bool(drift <= REPRODUCTION_TOLERANCE),
            "day3_environment": spec["reported_environment"],
        },
        "data": {
            "explained_rows": int(len(X_explain)),
            "holdout_rows": int(len(X_test)),
            "background_rows": int(len(background)),
            "encoded_columns": int(len(shap_result["encoded_names"])),
            "model_features": int(X_explain.shape[1]),
            "synthetic": bool(frame.attrs.get("synthetic", False)),
        },
        "validity": {
            "max_additivity_error_log_odds": round(max_additivity_error, 10),
            "note": "base_log_odds + sum(contributions) must equal the model's own "
            "logit for every customer. A non-zero value here means the attributions "
            "do not describe this model.",
        },
        "caveats": [
            "SHAP splits credit between correlated columns. This feature set is "
            "deliberately redundant (is_fiber vs InternetService, is_month_to_month "
            "vs Contract, avg_monthly_spend vs MonthlyCharges), so each share is "
            "part of a jointly-held signal, not a standalone importance.",
            "charge_delta is carried as a known-null control (EDA: r=+0.002 against "
            "churn). Its attribution is the floor a meaningless feature earns here.",
            "mean_shap in feature_importance is ~0 by construction (contributions "
            "are measured against the background mean and cancel across the "
            "population). Direction comes from level_effects, which conditions on "
            "the feature's value.",
            "These are the model's reasons, not causes. Nothing here licenses a claim "
            "that changing a feature would change a customer's behaviour.",
        ],
        "feature_importance": [
            {
                "feature": row.feature,
                "encoded_columns": int(row.encoded_columns),
                "mean_abs_shap": round(float(row.mean_abs_shap), 5),
                "mean_shap": round(float(row.mean_shap), 5),
                "max_abs_shap": round(float(row.max_abs_shap), 5),
            }
            for row in aggregated.itertuples()
        ],
        "encoded_importance_top": encoded_rank,
        "level_effects": effects,
        "redundancy_analysis": groups,
        "price_sign_check": paradox,
        "cases": cases,
    }
    return summary, shap_result, aggregated, X_explain


def _shap_version() -> str:
    try:
        import shap

        return str(shap.__version__)
    except Exception:  # pragma: no cover - shap is a hard dependency
        return "unavailable"


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SHAP explainability for the selected model")
    parser.add_argument("--csv", default=None, help="raw CSV to read (default: configured path)")
    parser.add_argument("--no-save", action="store_true", help="do not write json or figures")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    summary, shap_result, aggregated, X_explain = run(csv=args.csv)
    effects = summary["level_effects"]

    check = summary["reproduction_check"]
    print(
        f"\nmodel: {summary['model']['name']} explained with the "
        f"{summary['model']['explainer']} explainer "
        f"({summary['data']['explained_rows']} held-out customers, "
        f"{summary['data']['encoded_columns']} encoded columns)"
    )
    print(
        f"reproduction: day 3 reported holdout ROC-AUC "
        f"{check['day3_reported_holdout_roc_auc']:.4f}, refit scores "
        f"{check['refit_holdout_roc_auc']:.4f} "
        f"({'within' if check['within_tolerance'] else 'OUTSIDE'} tolerance)"
    )
    print(
        f"additivity: max |base + sum(shap) - logit| = "
        f"{summary['validity']['max_additivity_error_log_odds']:.2e}"
    )
    print(f"\ntop {TOP_N} features by mean |SHAP| (log-odds):")
    for entry in summary["feature_importance"][:TOP_N]:
        print(
            f"  {entry['feature']:<24} {entry['mean_abs_shap']:.4f}  "
            f"(signed mean {entry['mean_shap']:+.4f})"
        )

    if not args.no_save:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        figures = write_figures(shap_result, aggregated, X_explain, effects)
        summary["figures"] = figures
        path = config.REPORTS_DIR / SUMMARY_FILENAME
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {path}")
        for name in figures:
            print(f"wrote {config.FIGURES_DIR / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
