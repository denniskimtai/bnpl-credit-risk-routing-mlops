import json
import os
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from steps.predictor import route_prediction
except ModuleNotFoundError:
    from .steps.predictor import route_prediction

try:
    from explainability import compute_top_risk_factors, humanize_risk_factors
except ModuleNotFoundError:
    from .explainability import compute_top_risk_factors, humanize_risk_factors


DEFAULT_PACKAGE_DIR = Path("artifacts/model_packages/3953a0476ca4")


class BNPLApplication(BaseModel):
    age: int = Field(..., ge=18)
    employment_type: str
    monthly_income: float = Field(..., ge=0)
    credit_score: int = Field(..., ge=300, le=850)
    purchase_amount: float = Field(..., ge=0)
    product_category: str
    bnpl_installments: int = Field(..., ge=1)
    app_usage_frequency: float = Field(..., ge=0)
    location: str
    debt_to_income_ratio: float = Field(..., ge=0)
    risk_score: float = Field(..., ge=0)
    customer_segment: str


class PredictionRequest(BaseModel):
    applications: List[BNPLApplication]


class ModelPackage:
    def __init__(self, package_dir: Path) -> None:
        self.package_dir = package_dir
        self.manifest = self._load_json(package_dir / "manifest.json")
        self.deployment_plan = self._load_json(package_dir / "deployment_plan.json")
        self.registry_record = self._load_json(package_dir / "registry_record.json")
        self.feature_names = self._load_json(package_dir / "feature_names.json")["feature_names"]
        self.model = joblib.load(package_dir / "model.joblib")
        self.preprocessor = joblib.load(package_dir / "preprocessor.joblib")

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact file: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    @property
    def operating_policy(self) -> Dict[str, Any]:
        policy = self.deployment_plan.get("operating_policy") or {}
        if "auto_approve_threshold" not in policy or "auto_deny_threshold" not in policy:
            raise ValueError("Deployment plan is missing operating policy thresholds")
        return policy

    def predict(self, applications: List[BNPLApplication]) -> Dict[str, Any]:
        application_rows = [
            application.model_dump() if hasattr(application, "model_dump") else application.dict()
            for application in applications
        ]
        application_df = pd.DataFrame(application_rows)
        X_processed = self.preprocessor.transform(application_df)
        probabilities = self.model.predict_proba(X_processed)[:, 1]
        top_risk_factors = compute_top_risk_factors(
            model=self.model,
            X_processed=X_processed,
            feature_names=self.feature_names,
        )
        humanized_risk_factors = humanize_risk_factors(top_risk_factors)
        policy = self.operating_policy

        predictions = []
        for row_index, probability_default, risk_factors in zip(
            range(len(probabilities)),
            probabilities,
            humanized_risk_factors,
        ):
            decision_band = route_prediction(
                probability_default=float(probability_default),
                auto_approve_threshold=float(policy["auto_approve_threshold"]),
                auto_deny_threshold=float(policy["auto_deny_threshold"]),
            )
            predictions.append(
                {
                    "row_index": row_index,
                    "probability_default": float(probability_default),
                    "decision_band": decision_band,
                    "can_auto_decide": bool(self.deployment_plan.get("can_auto_decide", False)),
                    "deployment_mode": self.deployment_plan.get("deployment_mode"),
                    "registry_id": self.manifest.get("registry_id"),
                    "model_name": self.manifest.get("model_name"),
                    "top_risk_factors": risk_factors,
                }
            )

        return {
            "prediction_count": len(predictions),
            "predictions": predictions,
        }


def resolve_package_dir() -> Path:
    return Path(os.environ.get("BNPL_MODEL_PACKAGE_DIR", str(DEFAULT_PACKAGE_DIR)))


def create_app() -> FastAPI:
    app = FastAPI(title="BNPL Credit Risk Routing API", version="0.1.0")
    package_dir = resolve_package_dir()

    try:
        model_package = ModelPackage(package_dir)
    except Exception as exc:
        model_package = None
        startup_error = str(exc)
    else:
        startup_error = None

    @app.get("/health")
    def health() -> Dict[str, Any]:
        if model_package is None:
            return {
                "status": "unhealthy",
                "error": startup_error,
                "package_dir": str(package_dir),
            }
        return {
            "status": "ok",
            "registry_id": model_package.manifest.get("registry_id"),
            "model_name": model_package.manifest.get("model_name"),
            "deployment_mode": model_package.deployment_plan.get("deployment_mode"),
            "can_auto_decide": model_package.deployment_plan.get("can_auto_decide"),
        }

    @app.post("/predict")
    def predict(request: PredictionRequest) -> Dict[str, Any]:
        if model_package is None:
            raise HTTPException(status_code=503, detail=f"Model package unavailable: {startup_error}")
        if not request.applications:
            raise HTTPException(status_code=400, detail="At least one application is required")
        return model_package.predict(request.applications)

    return app


app = create_app()
