# BNPL Credit Risk Routing MLOps

An end-to-end MLOps prototype for BNPL credit-risk scoring, calibrated probability routing, fairness checks, artifact packaging, and a FastAPI inference service.

## What this project does

- Trains tabular credit-risk models for BNPL applications
- Uses chronological train/validation/test splitting by `transaction_date`
- Calibrates predicted default probabilities
- Routes decisions into `auto_approve`, `human_review`, and `auto_deny`
- Generates reviewer-friendly SHAP explanations
- Produces fairness and monitoring reports
- Packages deployable model artifacts with registry and policy metadata
- Serves predictions through a FastAPI API

## Current system status

The current promoted artifact is a **candidate routing baseline**, not a fully automated production approval model.

- Deployment mode: `shadow_or_review_routing`
- Automated decisions: disabled
- Preferred model package: `artifacts/model_packages/3953a0476ca4`

## Project structure

```text
data/
  Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv

src/
  api.py                     FastAPI inference service
  explainability.py          SHAP explanation helpers
  pipeline.py                Main ZenML pipeline
  time_split_eval.py         Offline chronological evaluation
  test_api.py                API smoke test
  test_train_prep.py         End-to-end offline pipeline smoke test
  steps/
    data_loader.py
    feature_engineer.py
    train_prep.py
    trainer.py
    calibrator.py
    validator.py
    fairness_report.py
    model_registry.py
    deployment_decision.py
    predictor.py
    monitoring_plan.py
    human_review.py
    artifact_persistence.py
```

## Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the offline pipeline

This runs the full chronological flow:

- split
- train
- calibrate
- validate
- fairness
- registry record
- deployment decision
- monitoring contract
- human review contract
- artifact packaging

```powershell
python -B src\test_train_prep.py
```

## Run the chronological evaluation only

```powershell
python -B src\time_split_eval.py
```

## Run the API smoke test

```powershell
python -B src\test_api.py
```

## Start the FastAPI service

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Health check:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

Prediction request:

```powershell
$body = @{
  applications = @(
    @{
      age = 32
      employment_type = "Salaried"
      monthly_income = 45000.0
      credit_score = 640
      purchase_amount = 1500.0
      product_category = "Electronics"
      bnpl_installments = 6
      app_usage_frequency = 7.5
      location = "USA"
      debt_to_income_ratio = 0.12
      risk_score = 145.0
      customer_segment = "Medium Risk"
    }
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

## Key outputs

- `probability_default`
- `decision_band`
- `can_auto_decide`
- `top_risk_factors`

## Artifact packages

Each evaluated model is stored as a versioned local package:

```text
artifacts/model_packages/<registry_id>/
```

Typical contents:

- `model.joblib`
- `preprocessor.joblib`
- `feature_names.json`
- `registry_record.json`
- `deployment_plan.json`
- `monitoring_contract.json`
- `human_review_contract.json`
- `fairness_report.json`
- `manifest.json`

## Main design choices

- Chronological validation is the default evaluation mode
- Calibration is applied before holdout evaluation and serving
- SHAP explanations are used for reviewer-facing transparency
- Fairness review is included in the offline evaluation flow
- Deployment is currently limited to review-routing, not auto-approval

## Current gaps

This repo is strong as an MLOps prototype, but it is not yet a fully production-ready credit decision platform. Remaining work includes:

- external model registry backend
- persistent review queue and decision store
- persistent monitoring event store
- automated regression test suite
- stricter fairness and governance review

## Supporting docs

- [problem_statement.md](./problem_statement.md)
- [architecture.md](./architecture.md)
- [system_design.md](./system_design.md)
- [TIME_VALIDATION_POLICY.md](./TIME_VALIDATION_POLICY.md)
- [FAIRNESS_POLICY.md](./FAIRNESS_POLICY.md)
- [EXPLAINABILITY_POLICY.md](./EXPLAINABILITY_POLICY.md)
- [DEPLOYMENT_POLICY.md](./DEPLOYMENT_POLICY.md)
- [MONITORING_POLICY.md](./MONITORING_POLICY.md)
- [HUMAN_REVIEW_POLICY.md](./HUMAN_REVIEW_POLICY.md)
