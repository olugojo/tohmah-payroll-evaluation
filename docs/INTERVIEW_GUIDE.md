# Explain this project in an interview

## 60-second answer

“I built a separate Python evaluation project to make the methods behind payroll analytics inspectable. It generates fictional data, builds past-only company lag features and compares two simple baselines with trained scikit-learn models. I select the model using validation months and measure MAE and RMSE on later held-out months. Separately, I evaluate fixed risk rules against injected scenarios, including approved exceptions and missed errors. The results are synthetic, not production fraud accuracy. I include tests, per-case outputs and a reproducible report.”

## Be ready to demonstrate

1. Run the tests and experiment from the README.
2. Explain `groupby(...).shift(...)` and why it prevents one company’s history entering another’s lags.
3. Show why changing the current or future target does not change current features.
4. Identify exactly which rows each `fit` call receives.
5. Explain why earlier test observations are allowed in rolling one-step forecasts.
6. Distinguish the selected ML candidate from the method recommended when baselines are eligible.
7. Calculate MAE and precision on a small example by hand.
8. Open `risk_predictions.csv` and explain one false positive and one false negative.
9. Explain why synthetic labels cannot establish real fraud detection quality.
10. Describe what additional evidence would be needed before deployment.

## Honest boundaries

The production TOHMAH Payroll application uses Gemini integration, rule-based risk review and historical-average forecasts. The trained forecasting model here is a separate learning project. No RAG or neural-network work is included. Code was developed with AI assistance; claim only the parts you understand and can reproduce.

## Profile consistency

Use the generated `artifacts/PROFILE_COPY.txt` as a starting point, retaining its synthetic-data qualification. Add the public repository link only after publication. Verify the actual Learn2Earn title and start date yourself; the project cannot establish which of the conflicting dates is true.
