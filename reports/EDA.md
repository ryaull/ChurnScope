# Exploratory analysis

Every number here is produced by `python -m churnscope.eda` and recorded in
[`eda_summary.json`](eda_summary.json); the figures in [`figures/`](figures)
come from the same run. Nothing on this page is hand-typed from a notebook
session, so re-running the script is enough to confirm it.

**Dataset:** 7,043 customers, 19 features. **1,869 churned (26.54%)**, 5,174
stayed — roughly a 1:2.8 class imbalance, mild enough that resampling is
probably unnecessary but sharp enough that accuracy will be a useless metric.
A model that predicts "stays" for everybody scores 73.5% accuracy, so day 3
reports ROC-AUC, precision, recall and F1 instead.

## What actually predicts churn

![Churn by service and contract attributes](figures/churn_by_category.png)

**Contract length dominates everything else.** Month-to-month customers churn
at **42.7%** (n=3,875); one-year at 11.3%, two-year at **2.8%** (n=1,695). That
is a 15× spread across a single column, and it is the strongest signal in the
dataset by a wide margin.

**Fiber optic is the problem product.** Fiber customers churn at **41.9%**
(n=3,096) against 19.0% for DSL and 7.4% for customers with no internet at all.
Fiber is also the most expensive tier, which makes the raw rate ambiguous on its
own — is it the price or the product? The `monthly_per_service` feature below is
an attempt to separate those two.

**Electronic check is a red flag.** 45.3% churn (n=2,365), against 15–19% for
the other three methods. The two *automatic* methods (bank transfer 16.7%,
credit card 15.2%) are nearly identical to each other and clearly separated from
the two manual ones, which is what motivates collapsing them into a single
`auto_payment` flag.

**Missing support services track churn hard.** No tech support → 41.6%; no
online security → 41.8%; with either → ~15%. Note the third level: "No internet
service" sits at 7.4%, the same as `InternetService == "No"`, because it *is*
the same customers. Treating that level as a "No" would blur a low-risk group
into a high-risk one — hence `num_addon_services` counts only explicit "Yes"
values, and `has_internet` carries the distinction separately.

**Paperless billing** churns at 33.6% vs 16.3%, probably a proxy for the
month-to-month/electronic-check segment rather than a cause in itself.

## Tenure

![Tenure profile](figures/tenure_profile.png)

Tenure is the strongest numeric predictor (r = **−0.352**), but the relationship
is distinctly non-linear: churn falls steeply over the first year and then
flattens.

| tenure (months) | churn rate | customers |
|---|---|---|
| 0–6 | **52.9%** | 1,481 |
| 7–12 | 35.9% | 705 |
| 13–24 | 28.7% | 1,024 |
| 25–48 | 20.4% | 1,594 |
| 49+ | **9.5%** | 2,239 |

Over half of the newest customers leave. A single linear tenure coefficient
cannot express a curve that drops 17 points in the first six months and 11
points across the next four years, so `tenure_bucket` gives linear models the
shape directly; tree models would find it anyway.

## Charges

![Charge distributions by outcome](figures/charges_by_outcome.png)

Churners pay **more per month** (mean 74.44 vs 61.27) but have accumulated
**less in total** (1,531.80 vs 2,549.91) — the latter is almost entirely a
restatement of tenure, not an independent signal.

![Correlation matrix](figures/correlation_matrix.png)

`TotalCharges` correlates **0.826** with `tenure`. That is severe
multicollinearity: the two columns are close to the same variable. Tree models
will not care; the logistic regression in day 3 runs inside a pipeline with
regularisation, which is the cheapest defence, and the coefficient on either
column should not be read as a standalone effect.

## Demographics mostly do not matter

![Churn by demographics](figures/churn_by_demographics.png)

- **gender**: 26.9% female vs 26.2% male — a 0.8-point gap on n≈3,500 per group.
  Effectively nothing. It stays in the feature set as a control, and day 4 should
  confirm SHAP gives it near-zero attribution.
- **PhoneService**: 26.7% vs 24.9%. Also near-nothing.
- **SeniorCitizen** *does* matter: **41.7%** vs 23.6%, though seniors are only
  16% of the base (n=1,142).
- **Partner** (19.7% vs 33.0%) and **Dependents** (15.5% vs 31.3%) each shift
  churn by 13–16 points in the same direction, which is why they are summed into
  `household_size`.

## Engineered features

![Engineered flags](figures/engineered_flags.png)

`src/churnscope/features.py` adds eleven columns. Each was proposed from
something on this page rather than generated speculatively, and the honest
result is that **four are strong, one is useless, and the rest are modest**:

| feature | rationale | correlation with churn |
|---|---|---|
| `monthly_per_service` | charge divided by services actually received | **+0.391** |
| `tenure_bucket` | tenure's non-linear shape | 52.9% → 9.5% across buckets |
| `is_month_to_month` | the single strongest column, isolated | 42.7% vs 6.8% |
| `auto_payment` | collapses 4 payment levels into the split that matters | 16.0% vs 34.7% |
| `avg_monthly_spend` | `TotalCharges / tenure`, the realised average | +0.193 |
| `household_size` | `Partner + Dependents` | −0.184 |
| `num_addon_services` | count of genuine add-ons | −0.088 |
| `charge_delta` | current charge minus historical average | **+0.002** |

Two results worth stating plainly:

**`monthly_per_service` (+0.391) is the strongest single numeric feature in the
dataset** — stronger than tenure (−0.352) and twice `MonthlyCharges` (+0.193).
Churners pay 16.48 per service against 12.81 for stayers. This is the answer to
the fiber question above: it is not simply that expensive customers leave, it is
that customers paying a lot *for little* leave. A customer on an expensive plan
with six add-ons is in much better shape than one paying nearly as much for
internet alone.

**`charge_delta` is a failure and is kept only as documentation.** The idea was
that a recent price rise would show up as a gap between the current monthly
charge and the historical average. It correlates **+0.0022** with churn — zero.
The reason is that `TotalCharges` in this dataset is very close to
`MonthlyCharges × tenure`: the two correlate at **0.9996**, with a median
relative error of 2%. The dataset simply does not carry a billing history, so
the difference is rounding noise rather than a price change. It is retained so that day 4's SHAP output
has a known-null feature to sanity-check against; if SHAP assigns it meaningful
importance, something is wrong with the explainer, not with the customer base.

`is_new_customer` (tenure ≤ 6) is deliberately redundant with the first
`tenure_bucket` level — both read 52.9% / n=1,481. It exists as a single binary
for the dashboard's segment filter in day 6, and the regularised pipeline can
drop whichever it prefers.

## What this implies for day 3

1. **Report ROC-AUC, precision, recall and F1 — never accuracy.** The 73.5%
   majority-class baseline is the number to beat, and it is beaten trivially.
2. **Expect contract type, tenure and `monthly_per_service` to carry the model.**
   If a trained model's importances disagree sharply with this page, suspect the
   pipeline before believing the model.
3. **Fit the preprocessor inside the cross-validation fold.** `features.build_preprocessor()`
   returns an unfitted `ColumnTransformer` for exactly this reason — standardising
   on the full dataset before splitting would leak test-set statistics into training.
4. **Watch the `TotalCharges`/`tenure` collinearity** when reading linear
   coefficients.

## Reproducing

```bash
python -m churnscope.data fetch
python -m churnscope.eda          # figures/ + eda_summary.json
python -m churnscope.features     # churn rate per engineered flag
```
