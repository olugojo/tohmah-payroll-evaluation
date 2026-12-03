"""Generate fictional data from documented scenarios, never production records."""
from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = {
    # Target labels describe injected scenarios, not human-confirmed fraud.
    "routine": (50, False),
    "approved_raise": (10, False),
    "duplicate_error": (5, True),
    "unapproved_raise": (5, True),
    "shared_account_authorized": (6, False),
    "shared_account_unverified": (3, True),
    "negative_net": (2, True),
    "net_exceeds_gross": (2, True),
    "stale_roster": (5, False),
    "post_termination_payment": (3, True),
    "small_allowance_error": (7, True),
    "engine_outlier_explained": (2, False),
}


def generate_forecasts(seed: int = 42, companies: int = 40) -> pd.DataFrame:
    """48 monthly observations per company, all fictional NGN amounts."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2021-01-01", "2024-12-01", freq="MS")
    records = []
    for company in range(companies):
        base = rng.uniform(2_000_000, 30_000_000)
        annual_growth = rng.uniform(0.03, 0.12)
        bonus = rng.uniform(0.10, 0.25)
        for t, month in enumerate(months):
            # Seasonal bonuses, growth and unpredictable shocks are synthetic.
            scale = (1 + annual_growth) ** (t / 12)
            seasonal = 1 + (bonus if month.month == 12 else 0)
            seasonal += 0.015 * np.sin(2 * np.pi * month.month / 12)
            noise = rng.normal(0, 0.012)
            shock = rng.uniform(-0.06, 0.06) if rng.random() < 0.05 else 0
            gross = round(max(base * scale * seasonal * (1 + noise + shock), 1), 2)
            records.append({"company_id": f"SYN-{company+1:03}",
                            "month": month.strftime("%Y-%m"),
                            "currency": "NGN", "gross_payroll": gross})
    return pd.DataFrame(records)


def generate_risk_cases(seed: int = 43, count: int = 1000) -> pd.DataFrame:
    """Simulate issue and legitimate-exception cases independently of rules."""
    rng = np.random.default_rng(seed)
    names = list(SCENARIOS)
    weights = np.array([SCENARIOS[n][0] for n in names], dtype=float)
    records = []
    for i, scenario in enumerate(rng.choice(names, size=count, p=weights/weights.sum())):
        previous = round(rng.uniform(80_000, 900_000), 2)
        gross = round(previous * rng.uniform(.97, 1.03), 2)
        shared, duplicates, status, engine = 1, 1, "active", False
        if scenario in {"approved_raise", "unapproved_raise"}:
            gross = round(previous * rng.uniform(1.30, 1.65), 2)
        if scenario.startswith("shared_account"):
            shared = int(rng.integers(2, 5))
        if scenario == "duplicate_error":
            duplicates = 2
        if scenario in {"stale_roster", "post_termination_payment"}:
            status = "terminated"
        if scenario == "engine_outlier_explained":
            engine = True
        if scenario == "small_allowance_error":
            gross = round(previous * 1.08, 2)
        net = round(gross * rng.uniform(.72, .94), 2)
        if scenario == "negative_net":
            net = -abs(net)
        if scenario == "net_exceeds_gross":
            net = round(gross * 1.1, 2)
        records.append(dict(case_id=f"CASE-{i+1:04}", previous_gross=previous,
                            gross=gross, net=net, shared_account_count=shared,
                            payroll_record_count=duplicates, current_status=status,
                            engine_flag=engine, scenario=scenario,
                            requires_followup=SCENARIOS[scenario][1]))
    return pd.DataFrame(records)


def validate_forecasts(frame: pd.DataFrame) -> None:
    required = {"company_id", "month", "currency", "gross_payroll"}
    if not required <= set(frame.columns) or frame.empty:
        raise ValueError("A nonempty forecast dataset with the documented columns is required.")
    if frame[list(required)].isna().any().any():
        raise ValueError("Missing required values.")
    if frame.duplicated(["company_id", "month"]).any():
        raise ValueError("Duplicate company/month observations.")
    if set(frame.currency) != {"NGN"}:
        raise ValueError("This demonstration supports only synthetic NGN observations.")
    if not np.isfinite(frame.gross_payroll).all() or (frame.gross_payroll <= 0).any():
        raise ValueError("Payroll totals must be finite and positive.")
    dates = pd.to_datetime(frame.month, format="%Y-%m", errors="raise")
    if not dates.dt.strftime("%Y-%m").eq(frame.month).all():
        raise ValueError("Use canonical YYYY-MM months.")
    for _, company in frame.assign(date=dates).groupby("company_id"):
        ordered = company.date.sort_values().dt.to_period("M").astype("int64")
        if len(ordered) < 4 or not ordered.diff().dropna().eq(1).all():
            raise ValueError("Companies need at least four consecutive monthly observations.")
