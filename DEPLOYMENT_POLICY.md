# Deployment Policy

## Current Deployment Mode
The current model should be deployed only as:

```text
shadow_or_review_routing
```

It is not approved for fully automated credit decisions because the Stage 5 recall gate is not met.

## Deployment Modes

```text
production_decision_service
  Allowed only when the model is a production_candidate and passes the strict registry gate.

shadow_or_review_routing
  Allowed for candidate routing baselines. The model may score applications, route
  low/medium/high risk cases, and collect outcomes, but final decisions require
  human controls.
```

## Required Controls For Current Mode

- Human review queue
- Shadow mode logging
- Manual override tracking
- Post-decision outcome collection

## Next Production Hardening Work

- Add a FastAPI inference service for review routing.
- Serialize model and preprocessor artifacts.
- Log every score, policy band, reviewer decision, and eventual repayment outcome.
- Add rollback and model-version lookup once an external registry backend is introduced.
