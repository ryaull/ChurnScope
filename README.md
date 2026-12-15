# ChurnScope

End-to-end customer churn prediction and explainability platform — from raw
data to a served, explained model.

Built on the [IBM Telco Customer Churn][telco] dataset: 7,043 customers,
19 features, a 26.5% churn rate.

[telco]: https://github.com/IBM/telco-customer-churn-on-icp4d

## Status

Day 2 of 7. The data layer and feature engineering are in place; modelling,
explainability, serving and the dashboard follow.

- [x] **Day 1** — Repo scaffold, dataset acquisition and cleaning, tests, CI
- [x] **Day 2** — EDA ([`reports/EDA.md`](reports/EDA.md)) and feature engineering
- [ ] **Day 3** — Model training: LogReg / RandomForest / XGBoost comparison
- [ ] **Day 4** — SHAP explainability and `EXPLAINABILITY.md`
- [ ] **Day 5** — FastAPI `/predict` endpoint with integration tests
- [ ] **Day 6** — Streamlit dashboard, Dockerfile, expanded CI
- [ ] **Day 7** — Final README with results, `RETROSPECTIVE.md`, v1.0.0 release

No model has been trained yet, so this README carries no performance
numbers. Results will be added as they are actually measured.

**Headline from the exploratory analysis** (full write-up in
[`reports/EDA.md`](reports/EDA.md)): contract type dominates — month-to-month
customers churn at 42.7% against 2.8% on a two-year contract — and the
strongest *engineered* signal is `monthly_per_service` (r = +0.391 with churn),
which beats tenure (−0.352). Customers who pay a lot and receive little are the
ones who leave. Accuracy is a trap here: predicting "stays" for everyone scores
73.5%.

## Quick start

```bash
git clone https://github.com/ryaull/ChurnScope.git
cd ChurnScope
python -m venv .venv && source .venv/bin/activate
pip install -e . && pip install -r requirements.txt

python -m churnscope.data fetch    # download the raw CSV into data/raw/
python -m churnscope.data clean    # write data/processed/telco_clean.csv
python -m churnscope.eda           # figures + reports/eda_summary.json
python -m churnscope.features      # churn rate per engineered flag
pytest -q
```

## Layout

```
src/churnscope/
  config.py      paths, feature lists, dataset URL and checksum
  data.py        download, load, clean, synthetic fallback
  features.py    engineered features + the sklearn preprocessor
  eda.py         figures and reports/eda_summary.json
data/raw/        downloaded CSV (git-ignored)
data/processed/  cleaned CSV (git-ignored)
tests/           offline tests + a 30-row fixture from the real data
reports/         EDA.md, eda_summary.json, figures/
models/          serialized models (git-ignored)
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
pre = features.build_preprocessor()        # unfitted, on purpose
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

## Development

```bash
ruff check src tests && ruff format --check src tests && pytest -q
```

CI runs the same three commands on Python 3.11 and 3.12.

## License

MIT — see [LICENSE](LICENSE).
