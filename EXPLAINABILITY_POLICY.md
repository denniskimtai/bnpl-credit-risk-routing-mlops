# Explainability Policy

## Purpose
The routing API now returns top risk factors for each prediction so reviewers can see why an application landed in a given decision band.

## Current Method
The deployed artifact uses the calibrated model for probabilities and policy routing, while explanations are computed from the underlying tree model with SHAP.

This means:

- calibrated probability drives `probability_default`
- calibrated threshold drives `decision_band`
- underlying tree model drives `top_risk_factors`

## Output Shape
Each prediction includes:

- `probability_default`
- `decision_band`
- `top_risk_factors`

Each risk factor includes:

- transformed feature name
- human-readable label
- effect summary
- signed contribution
- absolute contribution magnitude

## Current Limitation
The payload now adds reviewer-friendly labels such as `customer segment: High Risk` and short effect text such as `increased predicted default risk`.

The raw transformed feature key is still preserved for auditability.
