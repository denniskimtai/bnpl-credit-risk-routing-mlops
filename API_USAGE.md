# BNPL Inference API

## Purpose
The FastAPI service loads a saved model package and exposes BNPL risk routing endpoints.

Current package status:

```text
registry_status = candidate_routing_baseline
deployment_mode = shadow_or_review_routing
can_auto_decide = false
```

The API should support review routing, not irreversible automated credit decisions.

## Run Locally

```powershell
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

Health check:

```text
GET /health
```

Prediction:

```text
POST /predict
```

## Configure Model Package
By default, the API loads:

```text
artifacts/model_packages/3953a0476ca4
```

To use another package:

```powershell
$env:BNPL_MODEL_PACKAGE_DIR = "artifacts/model_packages/<registry_id>"
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

## Example Request

```json
{
  "applications": [
    {
      "age": 32,
      "employment_type": "Salaried",
      "monthly_income": 45000.0,
      "credit_score": 640,
      "purchase_amount": 1500.0,
      "product_category": "Electronics",
      "bnpl_installments": 6,
      "app_usage_frequency": 7.5,
      "location": "USA",
      "debt_to_income_ratio": 0.12,
      "risk_score": 145.0,
      "customer_segment": "Medium Risk"
    }
  ]
}
```

## Example Response

```json
{
  "prediction_count": 1,
  "predictions": [
    {
      "row_index": 0,
      "probability_default": 0.12,
      "decision_band": "auto_approve",
      "can_auto_decide": false,
      "deployment_mode": "shadow_or_review_routing",
      "registry_id": "3953a0476ca4",
      "model_name": "random_forest_balanced_calibrated",
      "top_risk_factors": [
        {
          "feature": "num__credit_score",
          "label": "credit score",
          "effect": "decreased predicted default risk",
          "contribution": -0.42,
          "magnitude": 0.42
        }
      ]
    }
  ]
}
```
