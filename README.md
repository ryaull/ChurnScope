# ChurnScope

End-to-end customer churn prediction and explainability platform — from raw
data to a served, explained model.

Built on the [IBM Telco Customer Churn][telco] dataset: 7,043 customers,
19 features, a 26.5% churn rate.

[telco]: https://github.com/IBM/telco-customer-churn-on-icp4d

## Status

Day 1 of 7. The data layer is in place; modelling, explainability, serving
and the dashboard follow.

- [x] **Day 1** — Repo scaffold, dataset acquisition and cleaning, tests, CI
- [ ] **Day 2** — EDA and feature engineering (`src/churnscope/features.py`)
- [ ] **Day 3** — Model training: LogReg / RandomForest / XGBoost comparison
- [ ] **Day 4** — SHAP explainability and `EXPLAINABILITY.md`
- [ ] **Day 5** — FastAPI `/predict` endpoint with integration tests
- [ ] **Day 6** — Streamlit dashboard, Dockerfile, expanded CI
- [ ] **Day 7** — Final README with results, `RETROSPECTIVE.md`, v1.0.0 release

No model has been trained yet, so this README carries no performance
numbers. Results will be added as they are actually measured.

## Quick start

```bash
git clone https://github.com/ryaull/ChurnScope.git
cd ChurnScope
python -m venv .venv && source .venv/bin/activate
pip install -e . && pip install -r requirements.txt

python -m churnscope.data fetch    # download the raw CSV into data/raw/
python -m churnscope.data clean    # write data/processed/telco_clean.csv
pytest -q
```

## Layout

```
src/churnscope/
  config.py      paths, feature lists, dataset URL and checksum
  data.py        download, load, clean, synthetic fallback
data/raw/        downloaded CSV (git-ignored)
data/processed/  cleaned CSV (git-ignored)
tests/           offline tests + a 30-row fixture from the real data
notebooks/       EDA (day 2)
reports/         metrics and figures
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

## Development

```bash
ruff check src tests && ruff format --check src tests && pytest -q
```

CI runs the same three commands on Python 3.11 and 3.12.

## License

MIT — see [LICENSE](LICENSE).
