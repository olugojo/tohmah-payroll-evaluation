# Synthetic dataset card

## Origin and permissions

Every observation is generated in Python with NumPy random generators. No production records, employee details, bank identifiers or scraped content are used. Company references are fictional `SYN-*` IDs. Amounts are fictional NGN values, not tax or salary advice.

## Forecast dataset

Default: 40 companies × 48 months = 1,920 observations. Company scales, annual growth and December bonus multipliers are sampled once per company. Monthly noise and occasional shocks are sampled independently. There is no real organisational policy, tax model, hiring plan or external economic signal.

One row is a company/month/currency gross total. Amounts must be positive and finite; months must be consecutive within each company. Missing data is rejected rather than silently treating a gap as a one-month lag. Forecast splitting and selection are documented in the README.

## Risk dataset

Default: 1,000 independent fictional cases with scenario names sampled from fixed weights. These weights are an exercise design, not an estimate of actual fraud prevalence.

| Scenario | Weight | Injected follow-up target |
|---|---:|---|
| routine | 50 | No |
| approved_raise | 10 | No |
| duplicate_error | 5 | Yes |
| unapproved_raise | 5 | Yes |
| shared_account_authorized | 6 | No |
| shared_account_unverified | 3 | Yes |
| negative_net | 2 | Yes |
| net_exceeds_gross | 2 | Yes |
| stale_roster | 5 | No |
| post_termination_payment | 3 | Yes |
| small_allowance_error | 7 | Yes |
| engine_outlier_explained | 2 | No |

`requires_followup` is a generator label; no person investigated these cases. Some labels distinguish situations that are indistinguishable using the available rule features. This intentionally demonstrates the need for additional context and human review.

Scenario names and target labels are never passed into the rule function. The risk thresholds are fixed in advance. Risk data does not train a classifier. It is a synthetic challenge benchmark for a heuristic baseline, not independent validation of a learned fraud detector.

## Appropriate use

Learning Python data preparation, reproducible experiments, baseline comparison and error analysis. Do not use the generated data or model for actual salary decisions, accusations, customer promises or regulatory reporting.

## Next evidence needed

Representative authorised data, documented collection and retention, independent expert annotation, agreement and adjudication, company/time-based backtesting, operational false-alarm costs and model monitoring.
