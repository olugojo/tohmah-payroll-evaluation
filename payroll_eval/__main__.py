"""Run: python -m payroll_eval --output artifacts --seed 42"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .data import generate_forecasts, generate_risk_cases
from .forecasting import forecast_experiment
from .reporting import charts, report
from .risk import risk_experiment


def run(output: Path, seed: int = 42) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    data = output/"data"
    data.mkdir(exist_ok=True)
    forecasts, risks = generate_forecasts(seed), generate_risk_cases(seed+1)
    forecasts.to_csv(data/"synthetic_payroll.csv", index=False, lineterminator="\n")
    risks.to_csv(data/"synthetic_risk_cases.csv", index=False, lineterminator="\n")
    digest = hashlib.sha256((data/"synthetic_payroll.csv").read_bytes()+(data/"synthetic_risk_cases.csv").read_bytes()).hexdigest()
    forecast, predictions = forecast_experiment(forecasts, seed)
    risk, risk_predictions = risk_experiment(risks)
    summary = dict(seed=seed, data_kind="synthetic_only", forecast_rows=len(forecasts),
                   companies=int(forecasts.company_id.nunique()), dataset_sha256=digest,
                   forecast=forecast, risk=risk)
    predictions.to_csv(output/"forecast_predictions.csv", index=False, lineterminator="\n")
    risk_predictions["reasons"] = risk_predictions.reasons.map(lambda reasons: ";".join(reasons))
    risk_predictions.to_csv(output/"risk_predictions.csv", index=False, lineterminator="\n")
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib")}}
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output/"environment.json").write_text(json.dumps(environment, indent=2)+"\n", encoding="utf-8")
    charts(forecast, predictions, risk, output)
    report(summary, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate fictional payroll data; no production access or API key.")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a non-negative seed.")
    result = run(args.output, args.seed)
    print(json.dumps({"report": str(args.output/"report.md"), "selected_ml": result["forecast"]["selected_ml"],
                      "test_metrics": result["forecast"]["test_metrics"],
                      "risk_precision": result["risk"]["precision"], "risk_recall": result["risk"]["recall"]}, indent=2))


if __name__ == "__main__":
    main()
