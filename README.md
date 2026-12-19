# ChurnScope

End-to-end customer churn prediction and explainability platform — from raw
data to a served, explained model.

Built on the [IBM Telco Customer Churn][telco] dataset: 7,043 customers,
19 features, a 26.5% churn rate.

[telco]: https://github.com/IBM/telco-customer-churn-on-icp4d

## Status

Day 6 of 7. Data, features, a trained and evaluated model, an
explainability layer, a serving API, a dashboard and containers are in
place; final polish and the release follow.

- [x] **Day 1** — Repo scaffold, dataset acquisition and cleaning, tests, CI
- [x] **Day 2** — EDA ([`reports/EDA.md`](reports/EDA.md)) and feature engineering
- [x] **Day 3** — Model training and comparison ([`reports/MODELS.md`](reports/MODELS.md))
- [x] **Day 4** — SHAP explainability ([`reports/EXPLAINABILITY.md`](reports/EXPLAINABILITY.md))
- [x] **Day 5** — FastAPI serving layer with integration tests
- [x] **Day 6** — Streamlit dashboard, Docker, container checks in CI
- [ ] **Day 7** — Final README with results, `RETROSPECTIVE.md`, v1.0.0 release

## Results

Measured on a stratified 20% holdout (1,409 customers) that was set aside
before any modelling and used exactly once. Full write-up in
[`reports/MODELS.md`](reports/MODELS.md); every number there is read out of
[`reports/metrics.json`](reports/metrics.json), which the training run writes.

| | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic regression** (selected) | **0.8447** | 0.6506 | 0.5059 | 0.8021 | 0.6205 |

At the default 0.50 cut the model catches **300 of the 374 customers who
actually left** (80.2% recall) at the cost of 293 false alarms. Raising the cut
to the F1-maximising 0.59 trades 30 of those catches for 76 fewer false alarms —
which point is right depends on the cost of a retention offer against the value
of a saved customer, an economic question this repository deliberately does not
answer for you.

**Three models, one conclusion.** Logistic regression (0.8468 mean CV ROC-AUC),
random forest (0.8432) and XGBoost (0.8382) span 0.0086 against a fold-to-fold
standard deviation of up to 0.0124 — they are **not meaningfully
distinguishable** on this data. The linear model wins the tie-break and is also
the cheapest to serve and easiest to explain, so the choice costs nothing even
if the ranking is noise. Good features, not an exotic learner, are what carries
this problem.

**Accuracy is a trap here**: predicting "stays" for everyone scores 73.46% and
catches nobody, which is why a `most_frequent` dummy sits in the comparison
table and why selection runs on ROC-AUC and PR-AUC instead.

**The model's price sign looks broken, and isn't.** Net of every
price-carrying column, SHAP says a *high* bill pushes a customer **toward
staying** — the opposite of the raw correlation, where churners pay 74.44 a
month against 61.27 for those who stay. Checking that against the labelled
data settles it: churn climbs with the bill across the population (11.2% in
the cheapest quartile to 32.9% in the priciest) but **reverses inside every
internet tier** (fiber 55.7% → 26.3%, DSL 33.4% → 6.8%, no internet 8.4% →
3.7%). It is a Simpson's paradox with `InternetService` as the confounder:
fiber customers both pay the most and churn the most, so price only looks
dangerous until you know who is on fiber. The model is right; the marginal
correlation is the misleading one. Full working in
[`reports/EXPLAINABILITY.md`](reports/EXPLAINABILITY.md).

**Headline from the exploratory analysis** (full write-up in
[`reports/EDA.md`](reports/EDA.md)): contract type dominates — month-to-month
customers churn at 42.7% against 2.8% on a two-year contract — and the
strongest *engineered* signal is `monthly_per_service` (r = +0.391 with churn),
which beats tenure (−0.352). Customers who pay a lot and receive little are the
ones who leave.

## Quick start

```bash
git clone https://github.com/ryaull/ChurnScope.git
cd ChurnScope
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m churnscope.data fetch    # download the raw CSV into data/raw/
python -m churnscope.data clean    # write data/processed/telco_clean.csv
python -m churnscope.eda           # figures + reports/eda_summary.json
python -m churnscope.features      # churn rate per engineered flag
python -m churnscope.train         # compare models -> reports/metrics.json
python -m churnscope.report        # render reports/MODELS.md from that JSON
python -m churnscope.explain       # SHAP -> reports/shap_summary.json + figures
python -m churnscope.explain_report  # render reports/EXPLAINABILITY.md from that JSON
pytest -q

uvicorn churnscope.api:app --reload   # serve it: http://127.0.0.1:8000/docs
streamlit run src/churnscope/dashboard.py   # explore it: http://localhost:8501
```

Or in containers, which need neither a local Python nor a local model:

```bash
docker compose run --rm train    # fetch the data and train into ./models
docker compose up api dashboard  # :8000/docs and :8501
```

The suite is fully offline — `pytest -q` passes without ever fetching the
dataset.

## Layout

```
src/churnscope/
  config.py      paths, feature lists, dataset URL and checksum
  data.py        download, load, clean, synthetic fallback
  features.py    engineered features + the sklearn preprocessor
  eda.py         figures and reports/eda_summary.json
  train.py       cross-validated model comparison, selection, holdout report
  report.py      renders reports/MODELS.md from reports/metrics.json
  explain.py     SHAP values, level/redundancy analysis, price-sign check
  explain_report.py  renders reports/EXPLAINABILITY.md from shap_summary.json
  serving.py     model loading + the record -> feature-frame path (no HTTP)
  schemas.py     pydantic request/response contract
  api.py         FastAPI app
  explain_live.py  serving-time SHAP: drivers for one hand-entered customer
  dashboard.py   Streamlit app (layout and chart specs only)
data/raw/        downloaded CSV (git-ignored)
data/processed/  cleaned CSV (git-ignored)
tests/           offline tests + a 30-row fixture from the real data
docs/screenshots/  dashboard screenshots used in this README
reports/         EDA.md, MODELS.md, EXPLAINABILITY.md, *.json, figures/
models/          serialized models (git-ignored — `churnscope.train` rebuilds them)
```

## The data layer

`churnscope.data` handles acquisition and cleaning. The raw CSV is
downloaded on demand and never committed — only a 30-row fixture lives in
`tests/fixtures/`, so the test suite runs fully offline.

Cleaning addresses the quirks this dataset is known for:

- `TotalCharges` is published as a string and is **blank for the 11
  customers with `tenure == 0`**, who have not been billed yet. It is
  coerced to numeric and those blanks become `0.0`.
- `Churn` (Yes/No) becomes an integer `churn` column.
- `customerID` is dropped — an identifier, not a feature.
- Unexpected target values or missing columns raise rather than pass
  silently.

The download is checksummed against a sha256 recorded in `config.py`. A
mismatch logs a warning rather than failing, so upstream drift surfaces
without breaking a pipeline.

### Synthetic fallback

Where the dataset is unreachable, `make_synthetic()` produces a
structurally identical frame — same columns, same `"No internet service"`
levels, same blank-`TotalCharges` quirk — with churn driven by a simple
logistic model over contract type, tenure, monthly charges and tech
support. It exists to keep the pipeline runnable, and its effect sizes are
invented: **synthetic output must never be reported as a finding about
real customers.**

```bash
python -m churnscope.data synthetic --rows 2000
```

## Features

`churnscope.features` turns the 19 cleaned columns into 30 model columns (65
after one-hot encoding) and exposes the preprocessor every model shares.

```python
from churnscope import data, features

frame = data.load_clean()
X, y = features.build_feature_frame(frame)
pre = features.build_preprocessor()  # unfitted, on purpose
```

Eleven engineered columns are added, each motivated by something measured in
[`reports/EDA.md`](reports/EDA.md) rather than guessed:

| feature | what it captures |
|---|---|
| `monthly_per_service` | charge per service actually received — the strongest numeric feature (r = +0.391) |
| `tenure_bucket` | tenure's non-linear shape: 52.9% churn at 0–6 months, 9.5% at 49+ |
| `avg_monthly_spend` | `TotalCharges / tenure`, falling back to `MonthlyCharges` for never-billed customers |
| `charge_delta` | current charge vs historical average — **measured at r = +0.002, i.e. useless**; kept as a known-null control for day 4's SHAP output |
| `num_addon_services` | count of genuine add-ons (`"No internet service"` is not a "No") |
| `household_size` | `Partner + Dependents` |
| `is_month_to_month`, `is_fiber`, `has_internet`, `auto_payment`, `is_new_customer` | binary flags isolating the segments with the widest churn gaps |

`build_preprocessor()` returns an **unfitted** `ColumnTransformer` so it can be
fitted inside each cross-validation fold — standardising on the full dataset
before splitting would leak test-set statistics into training. Unseen
categories encode to zeros rather than raising, so a new payment method at
serving time degrades gracefully.

## Modelling

`churnscope.train` runs one protocol and writes one report:

1. A stratified 20% holdout is removed **first** and not touched until the end.
2. The remaining 80% is scored with 5-fold stratified cross-validation. Every
   candidate is a `Pipeline` whose first step is a freshly built, unfitted
   preprocessor, so the scaler and one-hot encoder are fit on each training
   fold alone — a validation row never contributes to its own prediction.
   `tests/test_train.py` asserts this directly against the fitted scaler means.
3. The winner is chosen on mean CV ROC-AUC, ties broken on PR-AUC.
4. Its operating threshold is chosen by maximising F1 on **out-of-fold**
   predictions — never on the holdout.
5. The winner is refit on the full 80% and reported once on the 20%.

```bash
python -m churnscope.train            # full run: metrics.json + models/
python -m churnscope.train --quick    # 3 folds, no xgboost — smoke test only
```

The serialized artifact stores the pipeline, the selected threshold and the
feature list together, so day 5's API serves the same transformation that was
cross-validated rather than a re-derived one.

Synthetic runs are labelled. Because a synthetic CSV is schema-identical to the
real one, `save_synthetic()` writes a marker file beside it which `load_raw()`
turns into `frame.attrs["synthetic"]`; `metrics.json` records the flag and
`MODELS.md` prints a warning banner. Invented numbers cannot quietly become
reported results.

## Explainability

`churnscope.explain` refits the selected model on the day-3 training split and
computes SHAP values for all 1,409 held-out customers, then
`churnscope.explain_report` renders the write-up from the JSON — the same
no-drift rule the EDA and model reports follow.

```bash
python -m churnscope.explain         # shap_summary.json + 5 figures
python -m churnscope.explain_report  # EXPLAINABILITY.md
```

Two guards run on every execution and are printed into the report:

- **Reproduction.** The refit model is re-scored on the same holdout and
  compared against the ROC-AUC day 3 published (0.8447 vs 0.8447). If the two
  diverged, the attributions would be describing a different model, and the
  report says so in bold rather than quietly carrying on.
- **Additivity.** For every customer, base value + contributions must equal the
  model's own logit. The largest discrepancy is `0.0`. `tests/test_explain.py`
  asserts this rather than trusting it.

Three things the analysis is careful about:

**Magnitude is not direction.** The signed average of a contribution across the
population is ~0 *by construction*, so an "importance" chart cannot tell you
which way a feature pushes. Direction is asked conditionally — what a level
does for the customers who actually have it — and lives in a separate figure.

**Redundant columns split their credit.** `is_fiber` restates part of
`InternetService`; `is_month_to_month` restates part of `Contract`. SHAP
divides one signal between the columns carrying it, and every such pair here
splits to **identical five-decimal shares** (its symmetry axiom, visible in the
output). Quote the combined effect, not a half: fiber's real pull is +0.4432
log-odds, not the +0.2216 either column shows alone.

**A null control sets the floor.** `charge_delta` was kept from day 2 knowing
it was useless (r = +0.002). It earns 0.0361 mean |SHAP| — about 14× less than
`tenure` — which is what "a feature that means nothing" scores on this data,
and the yardstick for calling anything else small.

These are the model's reasons, not causes. Nothing here supports a claim that
changing a customer's plan would change their behaviour.

## Serving

```bash
python -m churnscope.train              # writes models/churn_model.joblib
uvicorn churnscope.api:app --reload     # interactive docs at /docs
```

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness — 200 even with no model loaded |
| `GET` | `/ready` | Readiness — 200 only when a request can be scored |
| `GET` | `/model` | What is served, and its holdout performance |
| `POST` | `/predict` | Score one customer |
| `POST` | `/predict/batch` | Score up to 1,000 customers in one call |

```console
$ curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{
    "customer": {"customerID":"SMOKE-HIGH","gender":"Male","SeniorCitizen":1,
      "Partner":"No","Dependents":"No","tenure":2,"PhoneService":"Yes",
      "MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No",
      "OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
      "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
      "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
      "MonthlyCharges":94.4,"TotalCharges":188.8}}'

{"prediction":{"customer_id":"SMOKE-HIGH","churn_probability":0.94022,
  "threshold":0.59,"will_churn":true,"risk_band":"critical"},
 "model_name":"logistic_regression","model_trained_at":"..."}
```

A two-month month-to-month fiber customer on electronic check scores 0.940;
a 68-month two-year DSL customer on bank transfer scores 0.022. Both are the
model applied to a made-up profile, not measured outcomes — what the
predictions are *worth* is the holdout table above.

### Four decisions worth stating

**The feature path is shared, not reimplemented.** `serving.to_feature_frame`
runs the same `features.add_engineered_features` the training run used, and a
test pushes the tracked fixture down both paths and asserts the two engineered
frames are identical — columns, values and dtypes. Train/serve skew is the
failure that leaves every route test green while every probability is quietly
wrong, so it gets a test that can actually catch it rather than a convention.

**Categorical levels are a closed contract.** Every categorical field is a
`Literal` built from `config.CATEGORICAL_LEVELS`, so `"Fiber Optic"` is a 422
naming the field. The training preprocessor uses
`OneHotEncoder(handle_unknown="ignore")`, which would otherwise answer that
typo with a confident probability computed from a silently zeroed feature.
The encoder is the net that stops the model crashing; the schema is the
contract. `extra="forbid"` rejects unknown fields for the same reason.

**A missing `TotalCharges` is accepted only at `tenure == 0`.** This is a
deliberate divergence from `data.clean`, which fills blanks with 0.0 and only
warns otherwise. That leniency is right for training — dropping rows would
bias the sample — and wrong for serving, where a missing total on a tenured
customer would be answered with a fabricated `avg_monthly_spend`.

**Every prediction carries the threshold that produced it.** The operating
cut is 0.59, chosen on out-of-fold predictions, not 0.5. A consumer that
assumed 0.5 would be using a threshold that was never evaluated, so the
threshold travels in the artifact, is echoed in every response, and can be
overridden per call when a retention team wants reach over precision.

Liveness and readiness are separate because the model artifact is a build
output and is git-ignored: "no model" is the normal state of a fresh clone,
not a crash. A missing model is a 503 whose body carries the command that
fixes it, and the app still starts and explains itself rather than refusing
to boot — an API that cannot start cannot tell you why.

Risk bands (`low` / `medium` / `high` / `critical`) are anchored to the
operating threshold rather than to round numbers, so they move with the model
if a retrain picks a different cut. They are presentation, not calibration.

## Dashboard

```bash
streamlit run src/churnscope/dashboard.py
```

![Scoring a customer](docs/screenshots/dashboard-score.png)

Three tabs: score a hand-entered customer and see what moved the
prediction, break the whole dataset down by cohort, and read the generated
reports. The app imports `churnscope.serving` directly instead of calling
the API over HTTP — a dashboard that needs a second process running first
is fragile for no gain, and the feature path is the same either way, since
both go through `serving.to_feature_frame()`. A probability shown here is
the probability `/predict` returns for the same customer, and a test
asserts exactly that.

Everything that computes anything lives in `churnscope.explain_live`; the
dashboard module is layout and two chart specifications. That is what makes
the numbers testable — a Streamlit script cannot be asserted on without a
browser, but the frame behind a chart can.

### Explaining one customer, not a population

`churnscope.explain` (day 4) refits the model and explains the whole
holdout. That is the wrong shape for a dashboard, which has one customer,
no label for them, and no appetite for refitting anything.
`explain_live.score_and_explain()` explains records against a background
population drawn from the dataset, reusing day 4's SHAP machinery rather
than reimplementing it.

Two things it refuses to fudge:

- **The background is named.** SHAP measures contributions against a
  reference population. The real dataset is git-ignored, so a fresh clone
  has none — and falling back silently to synthetic customers would produce
  confident attributions measured against invented people. The fallback
  happens, but the sidebar says so, in red. An explicitly supplied path that
  does not exist is an error rather than a reason to fall back.
- **Redundant columns are summed before being ranked.** The feature set is
  deliberately redundant (`is_fiber` restates part of `InternetService`),
  and SHAP's symmetry axiom splits a shared signal evenly between the
  columns carrying it — day 4 measured that split to five decimal places.
  So the dashboard folds contributions onto *drivers* before ranking them.
  Listing `is_fiber` and `InternetService` as two middling bars would be one
  large driver shown cut in half.

The caption under each chart reports the reconstruction error for that
request: base value plus the summed contributions against the model's own
logit. It is ~1e-16. A waterfall whose bars do not sum to the prediction
beside them is the easiest wrong thing to ship, so the number is recomputed
per request rather than taken on trust from the day-4 report.

### What the cohort view turned up: the scores are not calibrated

![Cohorts](docs/screenshots/dashboard-cohorts.png)

Showing mean predicted probability next to the observed rate made an
unflattering fact obvious. The model over-predicts churn everywhere:

| Contract | customers | mean predicted | actual |
|---|---:|---:|---:|
| Month-to-month | 3,875 | 0.627 | 0.427 |
| One year | 1,473 | 0.239 | 0.113 |
| Two year | 1,695 | 0.073 | 0.028 |

Overall the mean prediction is 0.413 against a 0.265 base rate, and the gap
holds in all ten predicted deciles. (Those figures score all 7,043
customers, most of which the model trained on, so they are an illustration
of the direction rather than a holdout estimate of the size — but the cause
below is structural, not a quirk of the sample.) This is not a bug; it is
`class_weight="balanced"`, which both sklearn candidates are fit with
(day 3 chose it to stop the models predicting "stays" for everyone). It
reweights the 26.5% base rate to an even one, which inflates the absolute
level while leaving the *ranking* untouched — and ranking is what ROC-AUC
measures, and the scale the 0.59 operating threshold was chosen on.

So a ChurnScope score is a risk score, not a probability of churn. The
dashboard says so where the numbers are shown. Calibrating it (Platt
scaling or isotonic regression on the holdout) is a real piece of work, so
it is written down as the clearest next step rather than quietly bolted on
at the end of a dashboard day.

The tab also runs day 4's `price_paradox_check()`, which reads the labels
only and never consults the model, against whatever is loaded: churn climbs
with the bill overall but reverses inside every internet tier.

## Containers

```bash
docker compose run --rm train    # python -m churnscope.data fetch && .train
docker compose up api dashboard
```

One image, two entry points — building separate images for the API and the
dashboard would be two chances for them to disagree about what is
installed. `data/`, `models/` and `reports/` are bind-mounted rather than
baked in, so a retrain is not a rebuild and the model a `train` run produces
is immediately visible to the other two services.

The image installs the package with `pip install -e .`, which is
load-bearing rather than lazy: `churnscope.config` resolves every project
path relative to `config.py`, so a copy under `site-packages` would look for
`data/`, `models/` and `reports/` next to the Python installation.

The container runs as a non-root user (uid 10001). If your bind-mounted
`models/` is not writable by it, run the one-shot training as root
(`docker compose run --rm --user root train`) or chown the directory.

CI builds the image on every push and then *runs* it: it waits for
`/health`, checks that `/ready` answers 503 when no artifact is mounted —
the app must say it cannot score rather than pretend it can — starts the
dashboard entry point and waits for its health endpoint, and validates the
compose file. A Dockerfile that builds but whose entry points do not come up
is a broken deliverable that a build-only check would pass.

## Development

```bash
ruff check src tests && ruff format --check src tests && pytest -q
```

CI runs the same three commands on Python 3.11 and 3.12, then builds and
exercises the container image in a separate job.

298 tests, all offline.

## License

MIT — see [LICENSE](LICENSE).
