from typing import Any, Dict

import pandas as pd
from sklearn.compose import ColumnTransformer
from zenml import step

try:
    from explainability import compute_top_risk_factors, humanize_risk_factors
except ModuleNotFoundError:
    from ..explainability import compute_top_risk_factors, humanize_risk_factors


def route_prediction(
    probability_default: float,
    auto_approve_threshold: float,
    auto_deny_threshold: float,
) -> str:
    """Map a default probability to the operating policy decision band."""
    if probability_default < auto_approve_threshold:
        return "auto_approve"
    if probability_default >= auto_deny_threshold:
        return "auto_deny"
    return "human_review"


@step
def predictor(
    model: Any,
    preprocessor: ColumnTransformer,
    application: pd.DataFrame,
    deployment_plan: Dict[str, Any],
    feature_names: list[str],
) -> Dict[str, Any]:
    """
    Score one or more BNPL applications and route them using the deployment policy.
    """
    operating_policy = deployment_plan.get("operating_policy") or {}
    auto_approve_threshold = operating_policy.get("auto_approve_threshold")
    auto_deny_threshold = operating_policy.get("auto_deny_threshold")

    if auto_approve_threshold is None or auto_deny_threshold is None:
        raise ValueError("deployment_plan must include operating policy thresholds")

    X_processed = preprocessor.transform(application)
    probabilities = model.predict_proba(X_processed)[:, 1]
    top_risk_factors = compute_top_risk_factors(
        model=model,
        X_processed=X_processed,
        feature_names=feature_names,
    )
    humanized_risk_factors = humanize_risk_factors(top_risk_factors)

    predictions = []
    for row_index, probability_default, risk_factors in zip(application.index, probabilities, humanized_risk_factors):
        decision_band = route_prediction(
            probability_default=float(probability_default),
            auto_approve_threshold=float(auto_approve_threshold),
            auto_deny_threshold=float(auto_deny_threshold),
        )
        predictions.append(
            {
                "row_index": int(row_index) if isinstance(row_index, int) else str(row_index),
                "probability_default": float(probability_default),
                "decision_band": decision_band,
                "can_auto_decide": bool(deployment_plan.get("can_auto_decide", False)),
                "deployment_mode": deployment_plan.get("deployment_mode"),
                "top_risk_factors": risk_factors,
            }
        )

    return {
        "prediction_count": len(predictions),
        "predictions": predictions,
    }
