# Feature Availability Audit

## Decision
The training pipeline now excludes:
- `repayment_delay_days`
- `missed_payments`

These fields describe repayment behavior after credit has already been issued. They are useful for portfolio monitoring or collections models, but they are not safe inputs for an application-time BNPL approval model.

The pipeline includes `app_usage_frequency` as an application-time behavioral feature.

## Current Feature Policy
Use features that are known at decision time:
- Applicant profile: `age`, `employment_type`, `location`
- Affordability and credit signals: `monthly_income`, `credit_score`, `debt_to_income_ratio`, `risk_score`, `customer_segment`
- Purchase context: `purchase_amount`, `product_category`, `bnpl_installments`
- App behavior: `app_usage_frequency`

## Validation Impact
An offline comparison showed that removing post-outcome fields reduces model signal:

```text
current feature set with post-outcome fields:
  test PR AUC: 0.709
  test ROC AUC: 0.776

application-time feature set:
  test PR AUC: 0.667
  test ROC AUC: 0.745

without risk_score/customer_segment:
  test PR AUC: 0.538
  test ROC AUC: 0.681
```

This is expected: leakage-like fields often improve offline metrics while making production predictions unrealistic.

## Follow-Up Questions
- Confirm whether `risk_score` and `customer_segment` are available before the BNPL decision.
- Confirm whether `app_usage_frequency` is measured before the transaction being scored.
- Define whether `transaction_date` should be used for seasonality once there is a time-aware validation strategy.
