"""Fixed heuristics evaluated against injected scenario labels, not fraud findings."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def flag_case(case: dict) -> list[str]:
    reasons = []
    if case["shared_account_count"] > 1:
        reasons.append("shared_account")
    if case["payroll_record_count"] > 1:
        reasons.append("duplicate_payroll")
    if case["gross"] < 0 or case["net"] < 0 or case["net"] > case["gross"]:
        reasons.append("invalid_amount")
    if case["current_status"] in {"retired", "terminated"}:
        reasons.append("currently_inactive")
    if case["previous_gross"] > 0 and abs(case["gross"]-case["previous_gross"])/case["previous_gross"] >= .25:
        reasons.append("salary_change")
    if case["engine_flag"]:
        reasons.append("engine_outlier")
    return reasons


def wilson_interval(successes: int, total: int) -> list[float] | None:
    """Approximate 95% binomial interval; a demonstration, not a deployment guarantee."""
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z*z/total
    centre = (p + z*z/(2*total))/denominator
    radius = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))/denominator
    return [max(0., centre-radius), min(1., centre+radius)]


def classification_metrics(actual, predicted) -> dict:
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", zero_division=0)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision_95_interval": wilson_interval(int(tp), int(tp+fp)),
            "recall_95_interval": wilson_interval(int(tp), int(tp+fn)),
            "zero_division_policy": "Precision/recall/F1 are reported as 0 when undefined; intervals are null when the relevant denominator is zero."}


def risk_experiment(cases: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    results = cases.copy()
    # Scenario and target labels are excluded from the inputs to the rules.
    feature_columns = ["shared_account_count", "payroll_record_count", "gross", "net",
                       "current_status", "previous_gross", "engine_flag"]
    results["reasons"] = [flag_case(c) for c in cases[feature_columns].to_dict("records")]
    results["predicted_followup"] = results.reasons.map(bool)
    results["outcome"] = np.select([
        results.requires_followup & results.predicted_followup,
        ~results.requires_followup & results.predicted_followup,
        results.requires_followup & ~results.predicted_followup], ["TP", "FP", "FN"], default="TN")
    scores = classification_metrics(results.requires_followup, results.predicted_followup)
    scores["cases"] = len(results)
    scores["synthetic_positive_rate"] = float(results.requires_followup.mean())
    scores["by_scenario"] = [{"scenario": scenario, "cases": len(part),
                              "flagged": int(part.predicted_followup.sum()),
                              "requires_followup": bool(part.requires_followup.iloc[0])}
                             for scenario, part in results.groupby("scenario")]
    scores["limitations"] = "Targets come from fictional injected scenarios, not independent human investigation. This deliberately includes approved exceptions and subtle missed errors. Scores measure this generator only; they are not real fraud accuracy. No threshold tuning or trained fraud model is used."
    return scores, results
