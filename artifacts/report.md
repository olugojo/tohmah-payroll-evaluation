# Synthetic payroll evaluation results

> Every record and target label is fictional. Results do not establish real payroll forecasting or fraud-detection performance.

## Experiment

- Seed: 42
- Forecast data: 1,920 company-months across 40 fictional companies.
- Risk data: 1,000 fictional cases; injected issue prevalence 26.0%.
- Dataset SHA-256: `df220b7afc81057fc77db33f39539e4bfe336ecf56a3e35aea3b0cb939563733`.

## Forecast protocol

One-month-ahead forecasts for known companies. Each test month uses only earlier observed payroll; model weights are fixed after the development refit. This is not a fixed-origin 12-month forecast or a new-company test.

Scalers and candidate models are fitted on training data only for selection. Five fixed ML candidates are ranked on validation MAE. The selected ML model is refitted on train + validation, then evaluated once on the held-out test period alongside both baselines.

| Split | Company-month rows | First month | Last month |
|---|---:|---|---|
| train | 1080 | 2021-04 | 2023-06 |
| validation | 240 | 2023-07 | 2023-12 |
| test | 480 | 2024-01 | 2024-12 |

### Validation selection

| Candidate | Validation MAE (NGN) | Validation RMSE (NGN) |
|---|---:|---:|
| ridge_alpha_0.1 | 300,133.53 | 508,620.75 |
| ridge_alpha_1.0 | 301,078.20 | 509,093.63 |
| ridge_alpha_10.0 | 305,496.13 | 513,767.03 |
| random_forest_depth_4 | 321,614.87 | 512,055.81 |
| random_forest_depth_8 | 308,772.53 | 501,709.86 |

Selected ML candidate: **ridge_alpha_0.1**.
Recommended method when baselines are also eligible, based only on validation MAE: **selected_ml**.

### Held-out test results

| Method | MAE (NGN) | RMSE (NGN) |
|---|---:|---:|
| previous_month | 759,003.29 | 1,634,810.39 |
| rolling_mean_3 | 643,810.22 | 1,409,257.76 |
| selected_ml | 309,164.91 | 477,122.63 |

![Forecast errors](forecast-errors.png)

![Forecast timeline](forecast-timeline.png)

MAE and RMSE are in synthetic NGN. Pooled absolute errors are influenced more by larger companies. This experiment does not test new-company generalisation, long-horizon forecasts, interval coverage or actual business impact.

## Risk-rule evaluation

Targets come from fictional injected scenarios, not independent human investigation. This deliberately includes approved exceptions and subtle missed errors. Scores measure this generator only; they are not real fraud accuracy. No threshold tuning or trained fraud model is used.

| Metric | Result |
|---|---:|
| Precision | 44.58% |
| Recall | 72.69% |
| F1 | 55.26% |
| True negatives / false positives | 505 / 235 |
| False negatives / true positives | 71 / 189 |

Approximate Wilson 95% interval for precision: 39.9%–49.3% under this synthetic sampling design.
Approximate Wilson 95% interval for recall: 67.0%–77.7% under this synthetic sampling design.

These intervals describe sampling uncertainty under the generator; they do not account for real-world distribution shift or uncertain labels.

![Risk confusion matrix](risk-confusion-matrix.png)

### Scenario-level error analysis

| Scenario | Cases | Flagged | Target requires follow-up |
|---|---:|---:|---|
| approved_raise | 99 | 99 | False |
| duplicate_error | 50 | 50 | True |
| engine_outlier_explained | 18 | 18 | False |
| negative_net | 19 | 19 | True |
| net_exceeds_gross | 17 | 17 | True |
| post_termination_payment | 23 | 23 | True |
| routine | 505 | 0 | False |
| shared_account_authorized | 62 | 62 | False |
| shared_account_unverified | 28 | 28 | True |
| small_allowance_error | 71 | 0 | True |
| stale_roster | 56 | 56 | False |
| unapproved_raise | 52 | 52 | True |

Approved raises, authorised shared accounts, stale roster statuses and explained outliers can produce false alarms. Small allowance errors may be missed because they are below the salary-change threshold. Human investigation remains necessary.

## Limitations and next steps

- Synthetic data was generated for software demonstration. Scenario labels reflect generator assumptions, not independent expert adjudication.
- The risk component is a rules baseline, not a trained fraud classifier. Its threshold was fixed before evaluation.
- The forecast is trained ML; it does not use Gemini, RAG or production payroll data.
- No production API latency, user volume, bank settlement or operational fraud-prevention claim is measured here.
- Next: collect permitted representative data, obtain independent labels, evaluate company/time slices, perform rolling-origin backtests and review false-alarm workload.

## Reproduction

Run `python -m payroll_eval` and `python -m unittest discover -s tests -v` from the repository root. See `summary.json`, `forecast_predictions.csv`, `risk_predictions.csv` and `environment.json` for inspectable evidence.
