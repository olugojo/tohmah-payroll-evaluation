# Synthetic Payroll Forecasting and Risk Evaluation

A small, inspectable Python project demonstrating **model training, chronological evaluation, rule-based risk analysis and error reporting**. It complements the private TOHMAH Payroll application without exposing its codebase, credentials or employee data.

> All data and labels are synthetic. No measured result here is a production payroll accuracy, verified fraud detection rate, customer count or banking claim.

## Measured demonstration results

- **1,920 synthetic company-months**, 40 fictional companies; 480 held-out test observations.
- Validation-selected **Ridge regression (alpha 0.1)**: test MAE **NGN 309,164.91**, versus **NGN 643,810.22** for the three-month mean (52.0% lower on this synthetic benchmark).
- Fixed risk rules: precision **44.6%**, recall **72.7%**; 235 false positives and 71 missed injected issues. These weaknesses are analysed, not hidden.
- **21 automated tests passed**; a repeated run reproduced the summary and prediction CSVs byte for byte in the recorded environment. CI is configured but has not run remotely.

These are fictional-data results, not production validation. See [the full report](artifacts/report.md) and [verification evidence](artifacts/verification.json).

## What this demonstrates

- pandas data preparation, input validation and company-specific lag features.
- Two forecasting baselines: previous month and rolling three-month mean.
- scikit-learn training: scaled Ridge regression and Random Forest candidates.
- Model selection on validation MAE, with a later untouched test period.
- Precision, recall, F1, confusion matrices and scenario-level false-alarm analysis for **fixed rules**, not a trained fraud model.
- Reproducible datasets, per-example predictions, dataset hashes, environment versions, charts and automated tests.

## Run it

Python **3.12** is the tested version. No API key, database or paid service is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m payroll_eval
```

On macOS/Linux, use `python3.12 -m venv .venv` and `.venv/bin/python`.

Read the **[measured report](artifacts/report.md)** and **[machine-readable summary](artifacts/summary.json)**. Re-running the command regenerates those files from the fixed seed. Timings are deliberately not presented as production API latency.

## Architecture

```mermaid
flowchart TD
    A[Seeded fictional data generator] --> B[Schema and continuity validation]
    B --> C[Past-only company lag features]
    C --> D[Chronological train / validation / test]
    D --> E[Fit ML candidates on training data]
    E --> F[Select on validation MAE]
    F --> G[Refit on development data]
    G --> H[Test selected ML and two baselines]
    A --> I[Fictional risk scenarios and injected labels]
    I --> J[Fixed review rules]
    J --> K[Confusion matrix and error analysis]
    H --> L[JSON, CSV, charts and report]
    K --> L
```

## Forecast design

The generator creates 40 fictional companies with monthly NGN totals from January 2021 through December 2024. Payroll contains growth, seasonal bonuses, random noise and occasional shocks. See [the data card](docs/DATA_CARD.md).

Features use only the three earlier observed months and the known calendar month. Ratios help share patterns across company scales. The model predicts a growth ratio, which is multiplied by the latest observed payroll. The current target and company ID are not model inputs.

Training ends June 2023; validation covers July–December 2023; testing covers January–December 2024. StandardScaler is fitted inside the Ridge pipeline on the appropriate development subset. Five predeclared ML candidates are ranked on validation MAE. Only the selected ML candidate and both baselines receive final test scores.

**Forecast horizon matters:** each test forecast is one month ahead using the observations actually available before that month. Previous test-month outcomes can be used once observed, but the trained model is not updated during testing. This is not forecasting all 12 test months from a single starting point. All test companies were seen during development.

The report also chooses a recommended method from ML and both baselines **using validation only**. If a simple baseline wins, that is retained rather than hidden.

## Risk design and limitations

Rules flag shared accounts, duplicates, invalid amounts, current inactive status, large gross-pay changes and existing engine flags. These simplified rules illustrate the approach; they are not a direct export of private application code.

Labels come from the injected scenario, not the rule output. Approved raises and authorised shared accounts intentionally resemble problematic cases. Small allowance errors can escape the checks. The report therefore shows both false positives and false negatives.

There are no human-adjudicated fraud labels in this project. Confidence intervals reflect synthetic sampling only and do not resolve distribution shift or label uncertainty. A flagged case is a request for review, never an accusation.

## Repository map

| Path | Purpose |
|---|---|
| `payroll_eval/data.py` | Fictional datasets and schema validation |
| `payroll_eval/forecasting.py` | Lag features, time splits, baselines and training |
| `payroll_eval/risk.py` | Rules, confusion matrix and intervals |
| `payroll_eval/reporting.py` | Charts, report and truthful profile wording |
| `tests/test_evaluation.py` | Leakage, scope, metric and edge-case checks |
| `artifacts/data/` | Reproducible synthetic input CSV files |
| `artifacts/*predictions.csv` | Inspectable predictions and errors |
| `artifacts/PROFILE_COPY.txt` | Measured CV/LinkedIn wording with limitations |
| `docs/INTERVIEW_GUIDE.md` | Explain and defend the implementation |

## What this does not claim

No RAG implementation, neural-network training, Gemini evaluation, real fund transfer, real company scale, production latency or demonstrated real-world fraud prevention. This evaluation model is not integrated into the production payroll application.

## References

- [scikit-learn: leakage and common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [scikit-learn: evaluation metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

Project code was developed with AI assistance. The portfolio owner should understand, reproduce and explain the work before claiming independent proficiency. See the tests and generated evidence rather than relying on skill keywords.
