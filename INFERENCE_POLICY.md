# Inference Policy

## Stage 8 Behavior
The predictor step scores incoming BNPL applications with the trained model and fitted preprocessor, then maps each score to the operating-policy band.

```text
probability_default < auto_approve_threshold
  decision_band = auto_approve

auto_approve_threshold <= probability_default < auto_deny_threshold
  decision_band = human_review

probability_default >= auto_deny_threshold
  decision_band = auto_deny
```

## Current Safety Constraint
Because the deployment plan is `shadow_or_review_routing`, the predictor returns:

```text
can_auto_decide = false
```

That means predictions should guide workflow routing, but not execute irreversible credit decisions without human controls.

## Explanations
Each prediction now also includes `top_risk_factors`, derived from SHAP on the underlying tree model.

## Expected Inputs
Applications must contain the same decision-time feature columns used during training:

- `age`
- `monthly_income`
- `credit_score`
- `purchase_amount`
- `bnpl_installments`
- `debt_to_income_ratio`
- `risk_score`
- `app_usage_frequency`
- `employment_type`
- `product_category`
- `customer_segment`
- `location`
