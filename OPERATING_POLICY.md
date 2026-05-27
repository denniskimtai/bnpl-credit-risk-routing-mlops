# BNPL Operating Policy

## Purpose
The current model is not strong enough to fully automate all BNPL decisions while meeting both precision and recall targets. It is useful as a decision-routing model:

- Low predicted default risk: auto-approve
- Medium predicted default risk: route to human review
- High predicted default risk: auto-deny or escalate to strict review

## Current Thresholds
The Stage 5 validator uses:

```text
auto-approve: predicted_default_probability < 0.30
human-review: 0.30 <= predicted_default_probability < selected high-risk threshold
auto-deny: predicted_default_probability >= selected high-risk threshold
```

The high-risk threshold is selected on the validation set to maximize recall while maintaining default-class precision of at least `0.80`.

## Registry Interpretation
The `approved_for_registry` flag remains strict and only passes if the model meets both:

```text
precision >= 0.80
recall >= 0.70
```

Until that passes, the model should be considered a routing baseline, not a fully approved production credit decision model.

## Next Decisions
Before production use, confirm:

- Whether `risk_score` and `customer_segment` are generated before the BNPL decision.
- Whether the business accepts auto-approval below the observed low-risk default rate.
- Whether high-risk cases should be auto-denied or routed to senior manual review.
- Whether recall target `0.70` is realistic under a precision target of `0.80`.
