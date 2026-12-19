"""Streamlit dashboard for exploring ChurnScope predictions and explanations.

Run it with::

    streamlit run src/churnscope/dashboard.py

The app calls :mod:`churnscope.serving` and :mod:`churnscope.explain_live`
directly rather than talking to the FastAPI service over HTTP. That is a
deliberate choice: the dashboard is for a person exploring the model, and
requiring a second process to be up first would make it fragile for no gain.
The feature path is the same either way — both the API and this app build their
model input with :func:`churnscope.serving.to_feature_frame`, which is the
function the train/serve skew test pins — so a probability shown here is the
probability the API returns for the same customer.

Everything that computes anything lives in :mod:`churnscope.explain_live`; what
is left here is layout, and the two chart specifications. That split is what
lets the numbers behind the charts be tested, since a Streamlit script cannot
be asserted on without a browser.

Charts follow the project's one visual rule: colour carries the *job*. The
driver chart encodes polarity (toward churn / toward staying), so it uses a
diverging blue<->red pair with the value printed on every bar; the cohort chart
compares two series, so it uses the first two categorical slots with a legend.
Both carry a table view underneath, which is also the relief for the light-mode
contrast warning on the orange slot.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from churnscope import config, data, explain, explain_live, features, serving

PAGE_TITLE = "ChurnScope"

#: Chart colours, per mode. The dark column is the same hues stepped for a dark
#: surface, not an automatic flip of the light one. Both sets were run through
#: the palette checks (CVD separation, normal-vision floor, contrast) before
#: being written down; the light orange sits below 3:1 on white, which is why
#: the cohort bars carry printed values and a table view.
PALETTE: dict[str, dict[str, str]] = {
    "light": {
        "churn": "#ec4647",
        "stay": "#257de0",
        "predicted": "#257de0",
        "actual": "#f47230",
        "axis": "#666666",
    },
    "dark": {
        "churn": "#eb6263",
        "stay": "#338ced",
        "predicted": "#338ced",
        "actual": "#e76624",
        "axis": "#9c9c9c",
    },
}

#: Band -> the status role it maps to. Status colour never travels alone: each
#: band ships with its label, and the probability is always shown as a number.
BAND_ICONS = {"low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"}

COHORT_COLUMNS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "tenure_bucket",
    "TechSupport",
    "PaperlessBilling",
]


# --------------------------------------------------------------------------
# cached loaders
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def _bundle() -> serving.ModelBundle:
    return serving.load_bundle()


@st.cache_resource(show_spinner="Building SHAP background…")
def _background(rows: int) -> explain_live.Background:
    return explain_live.load_background(n_rows=rows)


@st.cache_data(show_spinner=False)
def _metrics() -> dict[str, Any] | None:
    return serving.load_metrics()


@st.cache_data(show_spinner="Scoring customers…")
def _scored_cohort(_bundle_key: str, threshold: float) -> pd.DataFrame | None:
    """Score the full dataset, if it is present in this checkout."""
    if not config.RAW_CSV.exists():
        return None
    frame = data.clean(data.load_raw(config.RAW_CSV))
    engineered = features.add_engineered_features(frame)
    scored = explain_live.score_frame(_bundle(), frame, threshold=threshold)
    scored["tenure_bucket"] = engineered["tenure_bucket"]
    return scored


def theme_colors() -> dict[str, str]:
    """Palette for the viewer's current theme, defaulting to light."""
    mode = "light"
    try:
        theme = getattr(getattr(st, "context", None), "theme", None)
        if getattr(theme, "type", None) == "dark":
            mode = "dark"
    except Exception:  # noqa: BLE001 - theme is a nicety, never a hard failure
        pass
    return PALETTE[mode]


# --------------------------------------------------------------------------
# chart specifications (pure: frame in, chart out)
# --------------------------------------------------------------------------
def driver_frame(case: dict[str, Any]) -> pd.DataFrame:
    """One customer's drivers as a chartable frame, strongest effect first."""
    return pd.DataFrame(
        [
            {
                "driver": entry["label"],
                "shap_log_odds": entry["shap_log_odds"],
                "direction": entry["direction"],
                "values": ", ".join(f"{k}={v}" for k, v in entry["values"].items()),
            }
            for entry in case["drivers"]
        ]
    )


def driver_chart(frame: pd.DataFrame, colors: dict[str, str]) -> alt.Chart:
    """Signed contributions as a diverging bar chart.

    Horizontal bars because the category labels are words, sorted by magnitude
    because rank is the question, and labelled with their own values because
    the reader needs the number, not an estimate of a bar's length.
    """
    base = alt.Chart(frame).encode(
        y=alt.Y("driver:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(
            "shap_log_odds:Q",
            title="Contribution to churn log-odds",
            axis=alt.Axis(grid=True, gridOpacity=0.15, tickCount=6),
            scale=alt.Scale(nice=True, padding=28),
        ),
        tooltip=[
            alt.Tooltip("driver:N", title="Driver"),
            alt.Tooltip("shap_log_odds:Q", title="Log-odds", format="+.4f"),
            alt.Tooltip("direction:N", title="Pushes"),
            alt.Tooltip("values:N", title="Customer's values"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color(
            "direction:N",
            scale=alt.Scale(
                domain=["toward churn", "toward staying"],
                range=[colors["churn"], colors["stay"]],
            ),
            legend=alt.Legend(title=None, orient="top"),
        )
    )
    # Two label layers rather than one: a single layer has a single alignment,
    # which would push the value for a leftward bar back over the bar itself.
    text = alt.Text("shap_log_odds:Q", format="+.3f")
    positive = (
        base.transform_filter(alt.datum.shap_log_odds >= 0)
        .mark_text(align="left", baseline="middle", dx=6, color=colors["axis"])
        .encode(text=text)
    )
    negative = (
        base.transform_filter(alt.datum.shap_log_odds < 0)
        .mark_text(align="right", baseline="middle", dx=-6, color=colors["axis"])
        .encode(text=text)
    )
    return (bars + positive + negative).properties(height=max(200, 46 * len(frame)))


def cohort_chart(frame: pd.DataFrame, column: str, colors: dict[str, str]) -> alt.Chart:
    """Mean predicted probability against the observed rate, per level."""
    long = frame.melt(
        id_vars=[column, "customers"],
        value_vars=[c for c in ("mean_predicted", "actual_rate") if c in frame.columns],
        var_name="series",
        value_name="rate",
    )
    labels = {"mean_predicted": "Mean predicted", "actual_rate": "Actual churn rate"}
    long["series"] = long["series"].map(labels)

    order = [
        labels[k] for k in ("mean_predicted", "actual_rate") if labels[k] in set(long["series"])
    ]
    bars = (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=4, height=16)
        .encode(
            y=alt.Y(f"{column}:N", sort=None, title=None),
            x=alt.X(
                "rate:Q",
                title="Churn rate",
                axis=alt.Axis(format=".0%", tickCount=6, grid=True, gridOpacity=0.15),
            ),
            yOffset=alt.YOffset("series:N", sort=order),
            color=alt.Color(
                "series:N",
                sort=order,
                scale=alt.Scale(
                    domain=order,
                    range=[colors["predicted"], colors["actual"]][: len(order)],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip(f"{column}:N", title=column),
                alt.Tooltip("series:N", title=None),
                alt.Tooltip("rate:Q", title="Rate", format=".1%"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
            ],
        )
    )
    text = bars.mark_text(align="left", dx=4, color=colors["axis"]).encode(
        text=alt.Text("rate:Q", format=".0%")
    )
    return (bars + text).properties(height=max(200, 72 * frame[column].nunique()))


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def _sidebar(bundle: serving.ModelBundle, background: explain_live.Background) -> float:
    metrics = _metrics()
    with st.sidebar:
        st.subheader("Model")
        st.write(f"**{bundle.model_name}**")
        st.caption(f"trained {bundle.trained_at}")
        st.caption(f"artifact: `{bundle.path}`")

        selected = (metrics or {}).get("selected_model", {})
        holdout = selected.get("holdout", {})
        if holdout:
            st.subheader("Holdout performance")
            left, right = st.columns(2)
            left.metric("ROC-AUC", f"{holdout.get('roc_auc'):.4f}")
            right.metric("PR-AUC", f"{holdout.get('pr_auc'):.4f}")
            at_threshold = holdout.get("at_selected_threshold", {})
            if at_threshold:
                left.metric("Precision", f"{at_threshold.get('precision'):.4f}")
                right.metric("Recall", f"{at_threshold.get('recall'):.4f}")
            st.caption(
                f"{(metrics or {}).get('data', {}).get('holdout_rows', '?')} unseen customers. "
                "The three real candidates were not statistically distinguishable "
                "(see reports/MODELS.md) — logistic regression won the tie-break "
                "and is cheapest to serve."
            )
        else:
            st.info("No reports/metrics.json — holdout figures unavailable.")

        st.subheader("Operating threshold")
        threshold = st.slider(
            "Flag a customer at or above",
            min_value=0.05,
            max_value=0.95,
            value=float(bundle.threshold),
            step=0.01,
            help=(
                f"The model ships with {bundle.threshold:.2f}, chosen by maximising F1 "
                "on out-of-fold predictions. Lowering it catches more churners and "
                "raises the false-alarm rate."
            ),
        )

        st.subheader("SHAP background")
        st.caption(f"{background.rows} customers from `{background.origin}`")
        if background.caveat:
            st.warning(background.caveat)
    return threshold


def _render_case(case: dict[str, Any], payload: dict[str, Any], colors: dict[str, str]) -> None:
    probability = case["churn_probability"]
    band = case["risk_band"]
    left, middle, right = st.columns(3)
    left.metric("Churn probability", f"{probability:.1%}")
    middle.metric("Risk band", f"{BAND_ICONS.get(band, '')} {band}")
    right.metric(
        "Flagged",
        "yes" if case["will_churn"] else "no",
        help=f"at threshold {case['threshold']}",
    )

    st.markdown("#### What moved this prediction")
    st.caption(
        "Contributions are in log-odds, measured against the background population. "
        f"They start from a base of {case['base_log_odds']} and sum to "
        f"{case['total_log_odds']}, which is exactly this customer's score — the "
        f"reconstruction error over this request was {payload['additivity_error']:.2e}. "
        "Columns that restate one fact (InternetService and is_fiber, say) are summed "
        "into a single driver; SHAP splits a shared signal evenly between them, so "
        "quoting either half alone would halve the effect."
    )

    frame = driver_frame(case)
    st.altair_chart(driver_chart(frame, colors), use_container_width=True)
    with st.expander("Table view"):
        st.dataframe(frame, use_container_width=True, hide_index=True)


def _score_tab(
    bundle: serving.ModelBundle,
    background: explain_live.Background,
    threshold: float,
    colors: dict[str, str],
) -> None:
    st.caption(
        "Enter a customer and see the probability the API would return for them, "
        "with the drivers behind it. Read the number as a risk score rather than "
        "a calibrated probability — the Cohorts tab shows why."
    )
    preset_name = st.selectbox("Start from", list(explain_live.PRESETS), index=0)
    preset = explain_live.PRESETS[preset_name]

    record: dict[str, Any] = {}
    with st.form("customer"):
        tenure_col, monthly_col, total_col, senior_col = st.columns(4)
        record["tenure"] = tenure_col.number_input(
            "tenure (months)", min_value=0, max_value=120, value=int(preset["tenure"])
        )
        record["MonthlyCharges"] = monthly_col.number_input(
            "MonthlyCharges",
            min_value=0.0,
            max_value=500.0,
            value=float(preset["MonthlyCharges"]),
        )
        total = preset["TotalCharges"]
        record["TotalCharges"] = total_col.number_input(
            "TotalCharges",
            min_value=0.0,
            max_value=100_000.0,
            value=float(total) if total is not None else 0.0,
            help="Accepted as 0 only when tenure is 0 — the not-yet-billed case.",
        )
        record["SeniorCitizen"] = int(
            senior_col.selectbox(
                "SeniorCitizen", [0, 1], index=[0, 1].index(int(preset["SeniorCitizen"]))
            )
        )

        # The 15 categorical fields spread across three columns rather than one:
        # a single column leaves most of the form empty and pushes the submit
        # button below the fold.
        columns = st.columns(3)
        for position, column in enumerate(config.CATEGORICAL_FEATURES):
            levels = config.CATEGORICAL_LEVELS[column]
            record[column] = columns[position % 3].selectbox(
                column, levels, index=levels.index(preset[column]), key=f"cat_{column}"
            )
        submitted = st.form_submit_button("Score customer", type="primary")

    if not submitted:
        st.info("Adjust the fields and press **Score customer**.")
        return

    try:
        payload = explain_live.score_and_explain(bundle, [record], background, threshold=threshold)
    except serving.InvalidRecordError as exc:
        st.error(str(exc))
        return

    _render_case(payload["cases"][0], payload, colors)
    with st.expander("The record as the API would receive it"):
        st.json(record)


def _cohort_tab(bundle: serving.ModelBundle, threshold: float, colors: dict[str, str]) -> None:
    scored = _scored_cohort(str(bundle.path), threshold)
    if scored is None:
        st.info(
            "The dataset is not in this checkout (it is git-ignored by design). "
            "Fetch it with `python -m churnscope.data fetch` to explore cohorts."
        )
        return

    flagged = int(scored["will_churn"].sum())
    left, middle, right = st.columns(3)
    left.metric("Customers scored", f"{len(scored):,}")
    middle.metric("Flagged", f"{flagged:,}", help=f"at threshold {threshold:.2f}")
    if "churn" in scored.columns:
        right.metric("Actual churn rate", f"{scored['churn'].mean():.1%}")

    column = st.selectbox("Break down by", COHORT_COLUMNS, index=0)
    rates = explain_live.cohort_rates(scored, column)
    st.altair_chart(cohort_chart(rates, column, colors), use_container_width=True)
    with st.expander("Table view"):
        st.dataframe(rates, use_container_width=True, hide_index=True)
    st.caption(
        "Predicted and observed rates are shown side by side on purpose: a gap "
        "between them is worth seeing rather than smoothing over — and there is "
        "one. The mean prediction sits consistently above the observed rate in "
        "every cohort, because both sklearn candidates are fit with "
        '`class_weight="balanced"`, which reweights the 26.5% base rate to an '
        "even one. Ranking is unaffected (ROC-AUC measures exactly that, and the "
        "operating threshold was chosen on this same scale), but a predicted "
        "value should be read as a risk score, not as a calibrated probability "
        "of churn. Calibrating it is on the list, not done."
    )

    if "churn" in scored.columns:
        st.markdown("#### The price paradox")
        st.caption(
            "The model pushes high bills *toward staying*, which looks wrong next to "
            "the raw averages. This check reads the labels only — it never consults "
            "the model — and settles it: churn climbs with the bill overall, but "
            "reverses inside every internet tier. InternetService is the confounder."
        )
        paradox = explain.price_paradox_check(scored)
        st.json(paradox, expanded=False)


def _reports_tab() -> None:
    st.caption(
        "Generated reports, as committed. Every number in them is rendered from the "
        "JSON produced by the run that computed it, so the prose cannot drift from "
        "the data."
    )
    available = sorted(config.REPORTS_DIR.glob("*.md"))
    if not available:
        st.info("No reports yet. Run `python -m churnscope.eda`, `.train`, `.explain`.")
        return

    choice = st.selectbox("Report", [p.name for p in available])
    path = config.REPORTS_DIR / choice
    st.download_button("Download", path.read_bytes(), file_name=choice, mime="text/markdown")
    st.markdown(_inline_figures(path.read_text(encoding="utf-8")))

    figures = sorted(config.FIGURES_DIR.glob("*.png"))
    if figures:
        with st.expander(f"Figures ({len(figures)})"):
            for figure in figures:
                st.image(str(figure), caption=figure.name)


def _inline_figures(markdown: str) -> str:
    """Drop image tags from report markdown.

    Streamlit resolves relative image paths against the served app, not the
    repository, so the tags in the reports would render as broken images. The
    figures are shown from disk in their own expander instead.
    """
    out = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("![") and stripped.endswith(")"):
            continue
        out.append(line)
    return "\n".join(out)


def _no_model_page(exc: Exception) -> None:
    st.title(PAGE_TITLE)
    st.error(str(exc))
    st.markdown(
        "The trained artifact is a build output, not source, so it is git-ignored — "
        "a fresh clone having no model is the normal state, not a bug. Produce one:\n"
        "```bash\n"
        "python -m churnscope.data fetch\n"
        "python -m churnscope.train\n"
        "```\n"
        f"or point `${serving.MODEL_PATH_ENV}` at an existing artifact."
    )


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon="📉", layout="wide")

    try:
        bundle = _bundle()
    except serving.ModelUnavailableError as exc:
        _no_model_page(exc)
        return

    background = _background(explain_live.BACKGROUND_ROWS)
    colors = theme_colors()
    threshold = _sidebar(bundle, background)

    st.title(PAGE_TITLE)
    st.caption(
        "Churn prediction with per-customer explanations. Scores come from the same "
        "feature path the API serves, so a probability here is the probability "
        "`/predict` returns for the same customer."
    )

    score, cohort, reports = st.tabs(["Score a customer", "Cohorts", "Reports"])
    with score:
        _score_tab(bundle, background, threshold, colors)
    with cohort:
        _cohort_tab(bundle, threshold, colors)
    with reports:
        _reports_tab()


if __name__ == "__main__":
    main()
