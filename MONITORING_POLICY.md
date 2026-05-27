# Monitoring Policy

## Stage 9 Scope
The current monitoring step creates a control-plane contract for production observability. Live metrics begin once the model is connected to application scoring logs and eventual repayment outcomes.

## Metrics To Track

- Prediction count
- Score distribution
- Decision-band distribution
- Approval, review, and deny rates
- Feature missing rates
- Feature drift PSI
- Score drift PSI
- Manual override rate
- Eventual default rate by decision band
- Precision, recall, and Brier score after outcomes mature

## Alert Thresholds

```text
score_distribution_psi >= 0.10
feature_drift_psi >= 0.10
approval_rate_relative_change >= 0.20
auto_approve_default_rate >= 0.10
auto_deny_default_rate < 0.70
calibration_brier_score_increase >= 0.05
```

## Minimum Logging Fields

- Registry/model version
- Application id
- Prediction timestamp
- Input feature snapshot
- Predicted default probability
- Decision band
- Reviewer decision
- Manual override reason
- Repayment outcome
- Outcome observation date
