import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from payroll_eval.data import generate_forecasts, generate_risk_cases, validate_forecasts
from payroll_eval.forecasting import FEATURES, build_features, split_by_time, forecast_experiment, error_metrics
from payroll_eval.risk import flag_case, classification_metrics, risk_experiment, wilson_interval


class SyntheticDataTests(unittest.TestCase):
    def test_fixed_seed_is_reproducible(self):
        pd.testing.assert_frame_equal(generate_forecasts(42, 2), generate_forecasts(42, 2))
        pd.testing.assert_frame_equal(generate_risk_cases(42, 20), generate_risk_cases(42, 20))

    def test_different_seeds_change_data(self):
        self.assertFalse(generate_forecasts(42, 2).equals(generate_forecasts(43, 2)))

    def test_duplicate_month_is_rejected(self):
        data = generate_forecasts(companies=1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_forecasts(pd.concat([data, data.iloc[:1]]))

    def test_missing_month_is_not_silently_treated_as_adjacent(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            validate_forecasts(generate_forecasts(companies=1).drop(index=8))

    def test_mixed_currency_is_rejected(self):
        data = generate_forecasts(companies=1)
        data.loc[0, "currency"] = "GBP"
        with self.assertRaisesRegex(ValueError, "NGN"):
            validate_forecasts(data)

    def test_missing_and_nonfinite_values_are_rejected(self):
        for value in [float("nan"), float("inf"), -1]:
            data = generate_forecasts(companies=1)
            data.loc[5, "gross_payroll"] = value
            with self.assertRaises(ValueError):
                validate_forecasts(data)


class ForecastTests(unittest.TestCase):
    def test_current_and_future_targets_do_not_change_current_features(self):
        original = generate_forecasts(companies=2)
        changed = original.copy()
        changed.loc[(changed.company_id == "SYN-001") & (changed.month >= "2024-05"), "gross_payroll"] *= 7
        a, b = build_features(original), build_features(changed)
        selected = (a.company_id == "SYN-001") & (a.month <= "2024-05")
        pd.testing.assert_frame_equal(a.loc[selected, FEATURES], b.loc[selected, FEATURES])

    def test_lags_do_not_cross_company_boundaries(self):
        a = generate_forecasts(companies=2)
        b = a.copy()
        b.loc[b.company_id == "SYN-001", "gross_payroll"] *= 20
        x, y = build_features(a), build_features(b)
        pd.testing.assert_frame_equal(x.loc[x.company_id == "SYN-002", FEATURES], y.loc[y.company_id == "SYN-002", FEATURES])

    def test_split_is_chronological_and_disjoint(self):
        train, val, test = split_by_time(build_features(generate_forecasts(companies=2)))
        self.assertLess(train.month.max(), val.month.min())
        self.assertLess(val.month.max(), test.month.min())
        self.assertEqual(len(test), 24)
        self.assertFalse(set(train.index) & set(test.index))

    def test_fit_calls_never_include_test_rows(self):
        fits = []
        class SpyModel:
            def fit(self, x, y):
                fits.append(set(x.index))
                self.mean = float(y.mean())
                return self
            def predict(self, x):
                return np.repeat(self.mean, len(x))
        data = generate_forecasts(companies=2)
        rows = build_features(data)
        train, val, test = split_by_time(rows)
        with patch("payroll_eval.forecasting.candidate_models", return_value={"spy": SpyModel()}):
            summary, predictions = forecast_experiment(data)
        self.assertEqual(fits[0], set(train.index))
        self.assertEqual(fits[1], set(train.index) | set(val.index))
        self.assertTrue(all(not indices & set(test.index) for indices in fits))
        self.assertEqual(len(predictions), len(test))
        self.assertEqual(summary["selected_ml"], "spy")

    def test_metric_values_on_hand_calculated_example(self):
        values = error_metrics([10, 20], [12, 16])
        self.assertEqual(values["mae_ngn"], 3)
        self.assertAlmostEqual(values["rmse_ngn"], np.sqrt(10))

    def test_no_target_or_identifier_in_model_features(self):
        self.assertTrue(set(FEATURES).isdisjoint({"gross_payroll", "target_ratio", "company_id", "month"}))


class RiskTests(unittest.TestCase):
    def case(self, **updates):
        case = dict(shared_account_count=1, payroll_record_count=1, gross=100,
                    net=90, current_status="active", previous_gross=100, engine_flag=False)
        return case | updates

    def test_clean_case_has_no_flags(self):
        self.assertEqual(flag_case(self.case()), [])

    def test_threshold_boundary(self):
        self.assertIn("salary_change", flag_case(self.case(gross=125)))
        self.assertNotIn("salary_change", flag_case(self.case(gross=124.99)))

    def test_zero_baseline_does_not_divide_by_zero(self):
        self.assertNotIn("salary_change", flag_case(self.case(previous_gross=0)))

    def test_all_documented_rules_have_examples(self):
        flags = flag_case(self.case(shared_account_count=2, payroll_record_count=2,
                                    gross=200, net=210, current_status="terminated", engine_flag=True))
        self.assertEqual(len(flags), 6)

    def test_hand_calculated_confusion_matrix(self):
        metrics = classification_metrics([True, True, False, False], [True, False, True, False])
        self.assertEqual([metrics[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 1, 1])
        self.assertEqual(metrics["precision"], .5)
        self.assertEqual(metrics["recall"], .5)

    def test_zero_positive_denominators_are_explicit(self):
        metrics = classification_metrics([False, False], [False, False])
        self.assertEqual(metrics["precision"], 0)
        self.assertIsNone(metrics["precision_95_interval"])
        self.assertIsNone(metrics["recall_95_interval"])

    def test_interval_bounds(self):
        low, high = wilson_interval(8, 10)
        self.assertTrue(0 <= low <= .8 <= high <= 1)

    def test_generator_produces_false_alarms_and_missed_cases(self):
        metrics, cases = risk_experiment(generate_risk_cases())
        self.assertGreater(metrics["fp"], 0)
        self.assertGreater(metrics["fn"], 0)
        approved = cases[cases.scenario == "approved_raise"]
        self.assertTrue(approved.predicted_followup.all())
        self.assertFalse(approved.requires_followup.any())

    def test_target_and_scenario_are_not_read_by_rules(self):
        a = generate_risk_cases(count=20)
        b = a.copy()
        b["requires_followup"] = ~b.requires_followup
        b["scenario"] = "different_label"
        _, x = risk_experiment(a)
        _, y = risk_experiment(b)
        self.assertEqual(x.predicted_followup.tolist(), y.predicted_followup.tolist())


if __name__ == "__main__":
    unittest.main()
