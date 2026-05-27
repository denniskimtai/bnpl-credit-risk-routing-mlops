# Model Registry Policy

## Current Registry State
The BNPL model can be registered as a candidate routing baseline, but it is not approved as a fully automated production credit decision model.

## Registry Statuses

```text
production_candidate
  The model passed the strict Stage 5 gate:
  precision >= 0.80 and recall >= 0.70

candidate_routing_baseline
  The model did not pass the strict gate, but has documented validation evidence
  and can support low/medium/high risk routing with human review.
```

## Current Promotion Gate
The Stage 6 registry step reads the Stage 5 validation report and sets:

```text
approved_for_registry = test_report["approved_for_registry"]
registry_status = production_candidate if approved_for_registry else candidate_routing_baseline
```

## Required Evidence
Each registry record includes:

- model name and model type
- feature count
- selected decision threshold
- training metrics
- validation metrics
- holdout test metrics
- operating policy bands
- registry status

## Next Step
Before deployment, the project should add model serialization and an external registry backend such as MLflow, ZenML Model Control Plane, or a database-backed model metadata table.
