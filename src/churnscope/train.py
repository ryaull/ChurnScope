"""Model training and evaluation for ChurnScope.

The job of this module is to answer one question honestly: which model
should go into serving, and how well does it actually work on customers
it has never seen?

Protocol
--------
1. A stratified 20% slice is held out once, up front, and is not touched
   again until the very end. Every choice — model family, operating
   threshold — is made without it.
2. The remaining 80% is scored with 5-fold stratified cross-validation.
   Each candidate is a :class:`~sklearn.pipeline.Pipeline` whose first
   step is the unfitted preprocessor from :mod:`churnscope.features`, so
   scaling and one-hot encoding are fit on the training fold only. No
   statistic from a validation fold leaks into its own prediction.
3. The winner is picked on mean CV ROC-AUC (ties broken on PR-AUC).
4. Its operating threshold is chosen on out-of-fold predictions — again,
   never on the held-out slice — by maximising F1.
5. The winner is refit on the whole 80% and reported once on the 20%.

Why not accuracy
----------------
73.46% of customers do not churn, so a model that predicts "stays" for
everybody scores 73.46% accuracy and is worth nothing. A ``most_frequent``
dummy is included in the comparison to keep that number visible next to
the real models. Decisions here are made on ROC-AUC and PR-AUC, and the
recall/precision trade-off is reported explicitly.

Command line
------------
    python -m churnscope.train              # full run, writes metrics + model
    python -m churnscope.train --quick      # 3 folds, skip xgboost (smoke test)
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from churnscope import config, features

logger = logging.getLogger(__name__)

TEST_SIZE = 0.2
N_SPLITS = 5

# Metrics computed at a fixed probability cut. Threshold-free metrics
# (ROC-AUC, PR-AUC, Brier) are what model selection runs on; the rest
# describe one particular operating point.
DEFAULT_THRESHOLD = 0.5

MODEL_FILENAME = "churn_model.joblib"
METRICS_FILENAME = "metrics.json"


@dataclass(frozen=True)
class Candidate:
    """A named model plus a one-line rationale recorded in the report."""

    name: str
    estimator: Any
    note: str


def candidate_models(include_xgboost: bool = True) -> list[Candidate]:
    """Build the model line-up.

    ``class_weight="balanced"`` on the two sklearn learners and
    ``scale_pos_weight`` on xgboost push each model to care about the
    minority class instead of optimising the majority. That changes the
    precision/recall balance, not ROC-AUC, but it means the default 0.5
    cut is somewhere near useful rather than predicting "stays" almost
    everywhere.
    """
    candidates: list[Candidate] = [
        Candidate(
            name="baseline_majority",
            estimator=DummyClassifier(strategy="most_frequent"),
            note="Predicts the majority class for everyone. Present only to keep "
            "the 73.5% accuracy floor visible; it has no discriminative power.",
        ),
        Candidate(
            name="logistic_regression",
            estimator=LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
            ),
            note="Linear, fully interpretable, cheap to serve. The engineered "
            "tenure bucket gives it the non-linear tenure shape it cannot learn.",
        ),
        Candidate(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=config.RANDOM_STATE,
            ),
            note="Bagged trees; captures interactions without tuning. "
            "min_samples_leaf=5 keeps it from memorising single customers.",
        ),
    ]

    if include_xgboost:
        try:
            from xgboost import XGBClassifier
        except ImportError:  # pragma: no cover - exercised by --quick path
            logger.warning("xgboost not installed; skipping that candidate")
        else:
            # 2.7367 = (1 - churn_rate) / churn_rate on the training split.
            candidates.append(
                Candidate(
                    name="xgboost",
                    estimator=XGBClassifier(
                        n_estimators=400,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.9,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        scale_pos_weight=2.7367,
                        eval_metric="logloss",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=config.RANDOM_STATE,
                    ),
                    note="Boosted trees with shallow depth and a low learning "
                    "rate; the usual strong baseline on tabular churn data.",
                )
            )
    return candidates


def make_pipeline(estimator: Any) -> Pipeline:
    """Wrap an estimator behind a freshly built, unfitted preprocessor."""
    return Pipeline(
        [
            ("preprocess", features.build_preprocessor()),
            ("model", estimator),
        ]
    )


def _predict_proba(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Positive-class probability, falling back to the decision function."""
    if hasattr(pipeline, "predict_proba"):
        return np.asarray(pipeline.predict_proba(X))[:, 1]
    scores = np.asarray(pipeline.decision_function(X))
    return 1.0 / (1.0 + np.exp(-scores))


def threshold_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Precision / recall / F1 / accuracy at one probability cut."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "accuracy": round(float((tp + tn) / len(y_true)), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def ranking_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics. These are what model selection uses.

    A constant predictor has no ROC-AUC — every pair is tied — so it is
    reported as 0.5 rather than left undefined.
    """
    if len(np.unique(proba)) == 1:
        roc = 0.5
    else:
        roc = float(roc_auc_score(y_true, proba))
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
    }


def cross_validate_candidate(
    candidate: Candidate,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = N_SPLITS,
) -> dict[str, Any]:
    """Run stratified CV and return fold metrics plus out-of-fold predictions.

    Out-of-fold probabilities are kept because threshold selection needs a
    prediction for every training customer that was made by a model which
    did not see that customer.
    """
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    fold_rows: list[dict[str, float]] = []
    started = time.perf_counter()

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
        pipeline = make_pipeline(sklearn.clone(candidate.estimator))
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = _predict_proba(pipeline, X.iloc[valid_idx])
        oof[valid_idx] = proba

        y_valid = y.iloc[valid_idx].to_numpy()
        row = ranking_metrics(y_valid, proba)
        row.update(threshold_metrics(y_valid, proba, DEFAULT_THRESHOLD))
        row["fold"] = fold
        fold_rows.append(row)
        logger.info(
            "%s fold %d/%d roc_auc=%.4f pr_auc=%.4f recall=%.4f",
            candidate.name,
            fold,
            n_splits,
            row["roc_auc"],
            row["pr_auc"],
            row["recall"],
        )

    frame = pd.DataFrame(fold_rows)
    summary = {
        metric: {
            "mean": round(float(frame[metric].mean()), 4),
            "std": round(float(frame[metric].std(ddof=1)), 4),
        }
        for metric in ("roc_auc", "pr_auc", "brier", "precision", "recall", "f1", "accuracy")
    }

    return {
        "name": candidate.name,
        "note": candidate.note,
        "estimator": type(candidate.estimator).__name__,
        "params": {
            k: v
            for k, v in candidate.estimator.get_params().items()
            if not k.startswith("_") and isinstance(v, (int, float, str, bool, type(None)))
        },
        "cv_folds": fold_rows,
        "cv_summary": summary,
        "oof_proba": oof,
        "fit_seconds": round(time.perf_counter() - started, 2),
    }


def best_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Threshold that maximises F1 on out-of-fold predictions.

    Scanned on a fixed grid rather than on the unique probabilities, so the
    chosen value is reproducible and readable in the report.
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    index = int(np.argmax(scores))
    return float(grid[index]), round(float(scores[index]), 4)


def run(
    n_splits: int = N_SPLITS,
    include_xgboost: bool = True,
    csv: str | None = None,
) -> tuple[dict[str, Any], Pipeline]:
    """Execute the full protocol; return ``(report, fitted_pipeline)``."""
    from churnscope import data

    frame = data.clean(data.load_raw(csv))
    X, y = features.build_feature_frame(frame)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    logger.info(
        "train=%d (churn %.4f)  holdout=%d (churn %.4f)",
        len(X_train),
        y_train.mean(),
        len(X_test),
        y_test.mean(),
    )

    results = [
        cross_validate_candidate(c, X_train, y_train, n_splits=n_splits)
        for c in candidate_models(include_xgboost=include_xgboost)
    ]

    # --- selection: threshold-free, baseline excluded -----------------------
    real = [r for r in results if r["name"] != "baseline_majority"]
    winner = max(
        real, key=lambda r: (r["cv_summary"]["roc_auc"]["mean"], r["cv_summary"]["pr_auc"]["mean"])
    )
    logger.info("selected %s on mean CV ROC-AUC", winner["name"])

    y_train_arr = y_train.to_numpy()
    threshold, oof_f1 = best_threshold(y_train_arr, winner["oof_proba"])
    logger.info("operating threshold %.2f (out-of-fold F1 %.4f)", threshold, oof_f1)

    # --- refit on all of train, report once on the holdout -------------------
    chosen = next(c for c in candidate_models(include_xgboost) if c.name == winner["name"])
    final = make_pipeline(sklearn.clone(chosen.estimator))
    final.fit(X_train, y_train)
    test_proba = _predict_proba(final, X_test)
    y_test_arr = y_test.to_numpy()

    holdout = ranking_metrics(y_test_arr, test_proba)
    holdout["at_default_threshold"] = threshold_metrics(y_test_arr, test_proba, DEFAULT_THRESHOLD)
    holdout["at_selected_threshold"] = threshold_metrics(y_test_arr, test_proba, threshold)

    encoded_columns = int(final.named_steps["preprocess"].transform(X_train.head(1)).shape[1])

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "data": {
            "rows": int(len(frame)),
            "churn_rate": round(float(frame["churn"].mean()), 4),
            "train_rows": int(len(X_train)),
            "holdout_rows": int(len(X_test)),
            "model_columns": int(X.shape[1]),
            "encoded_columns": encoded_columns,
            "synthetic": bool(frame.attrs.get("synthetic", False)),
        },
        "protocol": {
            "holdout_fraction": TEST_SIZE,
            "cv_folds": n_splits,
            "random_state": config.RANDOM_STATE,
            "selection_metric": "mean cross-validated ROC-AUC (ties on PR-AUC)",
            "threshold_selection": "F1-maximising cut on out-of-fold predictions; "
            "the holdout is never used to choose anything",
        },
        "models": [{k: v for k, v in r.items() if k != "oof_proba"} for r in results],
        "selected_model": {
            "name": winner["name"],
            "reason": f"highest mean CV ROC-AUC ({winner['cv_summary']['roc_auc']['mean']:.4f})",
            "operating_threshold": threshold,
            "out_of_fold_f1_at_threshold": oof_f1,
            "cv_summary": winner["cv_summary"],
            "holdout": holdout,
        },
    }

    try:
        importance = _linear_or_tree_importance(final, X_train)
    except Exception as exc:  # pragma: no cover - diagnostic only
        logger.warning("importance extraction skipped: %s", exc)
    else:
        report["selected_model"]["top_features"] = importance

    return report, final


def _linear_or_tree_importance(pipeline: Pipeline, X: pd.DataFrame, top: int = 15):
    """Rough feature ranking for the selected model.

    Deliberately crude — coefficients for linear models, impurity gain for
    trees. Day 4 replaces this with SHAP, which is model-agnostic and
    accounts for feature interaction; this is only here so the day 3
    report is not silent about what the model keyed on.
    """
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    model = pipeline.named_steps["model"]
    if hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
        kind = "abs_coefficient"
    elif hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        kind = "impurity_or_gain"
    else:
        raise AttributeError("model exposes neither coef_ nor feature_importances_")

    order = np.argsort(values)[::-1][:top]
    return {
        "kind": kind,
        "caveat": "Single-model attribution without interaction effects. "
        "Day 4 (SHAP) supersedes this.",
        "features": [{"feature": names[i], "value": round(float(values[i]), 5)} for i in order],
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare churn models")
    parser.add_argument("--csv", default=None, help="raw CSV to read (default: configured path)")
    parser.add_argument("--folds", type=int, default=N_SPLITS, help="number of CV folds")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="3 folds and no xgboost — a smoke test, not a result",
    )
    parser.add_argument("--no-save", action="store_true", help="do not write model or metrics")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    folds = 3 if args.quick else args.folds
    report, pipeline = run(n_splits=folds, include_xgboost=not args.quick, csv=args.csv)

    selected = report["selected_model"]
    print(f"\nselected: {selected['name']} ({selected['reason']})")
    print("\ncross-validated comparison (mean +/- std over folds):")
    for entry in report["models"]:
        s = entry["cv_summary"]
        print(
            f"  {entry['name']:<20} roc_auc={s['roc_auc']['mean']:.4f}"
            f"+/-{s['roc_auc']['std']:.4f}  pr_auc={s['pr_auc']['mean']:.4f}"
            f"  f1={s['f1']['mean']:.4f}"
        )
    hold = selected["holdout"]
    print(
        f"\nholdout ({report['data']['holdout_rows']} customers): "
        f"roc_auc={hold['roc_auc']:.4f} pr_auc={hold['pr_auc']:.4f}"
    )
    points = (
        ("0.50", "at_default_threshold"),
        (f"{selected['operating_threshold']:.2f}", "at_selected_threshold"),
    )
    for label, key in points:
        point = hold[key]
        print(
            f"  @{label}: precision={point['precision']:.4f} "
            f"recall={point['recall']:.4f} f1={point['f1']:.4f} "
            f"accuracy={point['accuracy']:.4f}"
        )

    if not args.no_save and not args.quick:
        import joblib

        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = config.MODELS_DIR / MODEL_FILENAME
        joblib.dump(
            {
                "pipeline": pipeline,
                "threshold": selected["operating_threshold"],
                "model_name": selected["name"],
                "features": features.MODEL_FEATURES,
                "trained_at": report["generated_at"],
            },
            model_path,
        )
        metrics_path = config.REPORTS_DIR / METRICS_FILENAME
        metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {model_path}")
        print(f"wrote {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
