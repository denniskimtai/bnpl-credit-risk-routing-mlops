# Artifact Packaging

## Purpose
The artifact persistence step creates a local, versioned model package keyed by the Stage 6 `registry_id`.

This makes the model reproducible outside a single Python process and prepares the project for a real registry backend such as MLflow, ZenML Model Control Plane, or a database-backed internal registry.

## Package Layout

```text
artifacts/model_packages/<registry_id>/
  model.joblib
  preprocessor.joblib
  feature_names.json
  registry_record.json
  deployment_plan.json
  monitoring_contract.json
  human_review_contract.json
  manifest.json
```

## What Each File Means

- `model.joblib`: trained classifier.
- `preprocessor.joblib`: fitted training-only preprocessing graph.
- `feature_names.json`: transformed feature names used by the model.
- `registry_record.json`: model identity, validation evidence, and registry status.
- `deployment_plan.json`: deployment mode and required controls.
- `monitoring_contract.json`: metrics, alerts, and retraining triggers.
- `human_review_contract.json`: review queue and feedback-loop contract.
- `manifest.json`: package index for loading and inspection.

## Current Status
The current package should be treated as a candidate routing baseline, not an automated production decision model.

```text
registry_status = candidate_routing_baseline
deployment_mode = shadow_or_review_routing
can_auto_decide = false
```

Latest chronological package:

```text
artifacts/model_packages/3953a0476ca4
```
