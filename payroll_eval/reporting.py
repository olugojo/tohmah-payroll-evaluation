"""Human-readable and machine-readable experiment evidence."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile

# Honor caller configuration; otherwise use a writable cache on Windows and CI.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tohmah-payroll-evaluation-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def charts(forecast: dict, predictions: pd.DataFrame, risk: dict, output: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    methods = list(forecast["test_metrics"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, metric, title in zip(axes, ["mae_ngn", "rmse_ngn"], ["MAE", "RMSE"]):
        values = [forecast["test_metrics"][m][metric]/1e6 for m in methods]
        ax.bar([m.replace("_", " ") for m in methods], values, color=["#64748b", "#b58b39", "#173f67"])
        ax.set_title(title+" on held-out 2024 months")
        ax.set_ylabel("Millions of synthetic NGN (lower is better)")
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Forecast comparison | Fictional data, not production performance", fontsize=12)
    fig.savefig(output/"forecast-errors.png", dpi=160)
    plt.close(fig)
    mean = predictions.groupby("month")[["gross_payroll", *methods]].mean()/1e6
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    for name in mean:
        ax.plot(mean.index, mean[name], label=name.replace("_", " "), marker="o", markersize=3)
    ax.set_title("Average company payroll | Rolling one-month-ahead test, synthetic data")
    ax.set_ylabel("Millions of synthetic NGN")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(ncol=2)
    fig.savefig(output/"forecast-timeline.png", dpi=160)
    plt.close(fig)
    matrix = [[risk["tn"], risk["fp"]], [risk["fn"], risk["tp"]]]
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.imshow(matrix, cmap="Blues")
    for y in range(2):
        for x in range(2):
            ax.text(x, y, str(matrix[y][x]), ha="center", va="center", fontsize=22,
                    color="white" if matrix[y][x] > max(sum(matrix, []))/2 else "black")
    ax.set_xticks([0, 1], ["No flag", "Flag"])
    ax.set_yticks([0, 1], ["No issue injected", "Issue injected"])
    ax.set_xlabel("Fixed-rule output")
    ax.set_ylabel("Synthetic scenario label")
    ax.set_title("Risk-rule confusion matrix\nScenario labels are not verified fraud")
    fig.savefig(output/"risk-confusion-matrix.png", dpi=160)
    plt.close(fig)


def report(summary: dict, output: Path) -> None:
    forecast, risk = summary["forecast"], summary["risk"]
    lines = ["# Synthetic payroll evaluation results", "",
             "> Every record and target label is fictional. Results do not establish real payroll forecasting or fraud-detection performance.", "",
             "## Experiment", "", f"- Seed: {summary['seed']}",
             f"- Forecast data: {summary['forecast_rows']:,} company-months across {summary['companies']} fictional companies.",
             f"- Risk data: {risk['cases']:,} fictional cases; injected issue prevalence {risk['synthetic_positive_rate']:.1%}.",
             f"- Dataset SHA-256: `{summary['dataset_sha256']}`.", "",
             "## Forecast protocol", "", forecast["protocol"], "",
             "Scalers and candidate models are fitted on training data only for selection. Five fixed ML candidates are ranked on validation MAE. The selected ML model is refitted on train + validation, then evaluated once on the held-out test period alongside both baselines.", "",
             "| Split | Company-month rows | First month | Last month |", "|---|---:|---|---|"]
    for name, split in forecast["splits"].items():
        lines.append(f"| {name} | {split['rows']} | {split['first_month']} | {split['last_month']} |")
    lines += ["", "### Validation selection", "", "| Candidate | Validation MAE (NGN) | Validation RMSE (NGN) |", "|---|---:|---:|"]
    for name, score in forecast["validation_candidates"].items():
        lines.append(f"| {name} | {score['mae_ngn']:,.2f} | {score['rmse_ngn']:,.2f} |")
    lines += ["", f"Selected ML candidate: **{forecast['selected_ml']}**.",
              f"Recommended method when baselines are also eligible, based only on validation MAE: **{forecast['recommended_from_validation']}**.", "",
              "### Held-out test results", "", "| Method | MAE (NGN) | RMSE (NGN) |", "|---|---:|---:|"]
    for name, score in forecast["test_metrics"].items():
        lines.append(f"| {name} | {score['mae_ngn']:,.2f} | {score['rmse_ngn']:,.2f} |")
    lines += ["", "![Forecast errors](forecast-errors.png)", "", "![Forecast timeline](forecast-timeline.png)", "",
              "MAE and RMSE are in synthetic NGN. Pooled absolute errors are influenced more by larger companies. This experiment does not test new-company generalisation, long-horizon forecasts, interval coverage or actual business impact.", "",
              "## Risk-rule evaluation", "", risk["limitations"], "",
              "| Metric | Result |", "|---|---:|",
              f"| Precision | {risk['precision']:.2%} |", f"| Recall | {risk['recall']:.2%} |", f"| F1 | {risk['f1']:.2%} |",
              f"| True negatives / false positives | {risk['tn']} / {risk['fp']} |",
              f"| False negatives / true positives | {risk['fn']} / {risk['tp']} |", ""]
    for name in ("precision", "recall"):
        interval = risk[f"{name}_95_interval"]
        lines.append(f"Approximate Wilson 95% interval for {name}: {interval[0]:.1%}–{interval[1]:.1%} under this synthetic sampling design." if interval else f"{name} interval: undefined.")
    lines += ["", "These intervals describe sampling uncertainty under the generator; they do not account for real-world distribution shift or uncertain labels.", "",
              "![Risk confusion matrix](risk-confusion-matrix.png)", "",
              "### Scenario-level error analysis", "", "| Scenario | Cases | Flagged | Target requires follow-up |", "|---|---:|---:|---|"]
    for item in risk["by_scenario"]:
        lines.append(f"| {item['scenario']} | {item['cases']} | {item['flagged']} | {item['requires_followup']} |")
    lines += ["", "Approved raises, authorised shared accounts, stale roster statuses and explained outliers can produce false alarms. Small allowance errors may be missed because they are below the salary-change threshold. Human investigation remains necessary.", "",
              "## Limitations and next steps", "",
              "- Synthetic data was generated for software demonstration. Scenario labels reflect generator assumptions, not independent expert adjudication.",
              "- The risk component is a rules baseline, not a trained fraud classifier. Its threshold was fixed before evaluation.",
              "- The forecast is trained ML; it does not use Gemini, RAG or production payroll data.",
              "- No production API latency, user volume, bank settlement or operational fraud-prevention claim is measured here.",
              "- Next: collect permitted representative data, obtain independent labels, evaluate company/time slices, perform rolling-origin backtests and review false-alarm workload.", "",
              "## Reproduction", "", "Run `python -m payroll_eval` and `python -m unittest discover -s tests -v` from the repository root. See `summary.json`, `forecast_predictions.csv`, `risk_predictions.csv` and `environment.json` for inspectable evidence."]
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    ml = forecast["test_metrics"]["selected_ml"]
    copy = (f"PROJECT: Synthetic Payroll Forecasting and Risk Evaluation\n\n"
            f"Built a reproducible Python evaluation project using pandas and scikit-learn on {summary['forecast_rows']:,} synthetic company-months across {summary['companies']} fictional companies. "
            f"Compared previous-month and rolling-average baselines with a validation-selected {forecast['selected_ml']} model using chronological splits; evaluated {forecast['splits']['test']['rows']} held-out company-months "
            f"with MAE {ml['mae_ngn']:,.2f} and RMSE {ml['rmse_ngn']:,.2f} in synthetic NGN.\n\n"
            f"Evaluated fixed payroll-review rules on {risk['cases']:,} generated scenarios, reporting precision {risk['precision']:.1%}, recall {risk['recall']:.1%}, false positives and missed issues. "
            "These are synthetic benchmark results, not production fraud accuracy.\n\n"
            "Existing TOHMAH Payroll description: Integrated Gemini for read-only assistance; implemented rule-based payroll risk checks and historical-average forecasting using Python FastAPI and PostgreSQL. "
            "The separate evaluation project demonstrates model training; it is not deployed inside the payroll app.\n\n"
            "Use only after you can explain the code and reproduce the run. Add a public repository URL after publication. Do not claim RAG, neural-network training, real customer scale or independently labelled fraud data. "
            "Confirmed fellowship details: Learn2Earn — AI Engineering Fellow — July 2026–Present. Use these consistently across your CV and LinkedIn.\n")
    (output/"PROFILE_COPY.txt").write_text(copy, encoding="utf-8")
