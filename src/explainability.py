from typing import Any, Dict, List, Optional

import numpy as np

try:
    import shap
except ImportError:  # pragma: no cover - optional dependency behavior
    shap = None


def unwrap_base_estimator(model: Any) -> Any:
    """Unwrap calibrated wrappers to reach the underlying predictive model."""
    current = model

    if hasattr(current, "calibrated_classifiers_") and current.calibrated_classifiers_:
        current = current.calibrated_classifiers_[0].estimator

    if hasattr(current, "estimator"):
        current = current.estimator

    return current


def compute_top_risk_factors(
    model: Any,
    X_processed: Any,
    feature_names: List[str],
    top_k: int = 5,
) -> List[List[Dict[str, float]]]:
    """
    Compute top absolute SHAP contributions per row for tree-based models.
    """
    if shap is None:
        return [[] for _ in range(len(X_processed))]

    base_model = unwrap_base_estimator(model)
    model_type_name = type(base_model).__name__.lower()
    if "xgb" not in model_type_name and "forest" not in model_type_name and "tree" not in model_type_name:
        return [[] for _ in range(len(X_processed))]

    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer.shap_values(X_processed)

    if isinstance(shap_values, list):
        shap_array = np.asarray(shap_values[-1])
    else:
        shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        shap_array = shap_array[:, :, -1]

    top_factors: List[List[Dict[str, float]]] = []
    for row_values in shap_array:
        ranking = np.argsort(np.abs(row_values))[::-1][:top_k]
        factors = [
            {
                "feature": str(feature_names[index]),
                "contribution": float(row_values[index]),
                "magnitude": float(abs(row_values[index])),
            }
            for index in ranking
        ]
        top_factors.append(factors)

    return top_factors


def humanize_feature_name(feature_name: str) -> str:
    """Convert transformed feature names into reviewer-friendly labels."""
    if "__" in feature_name:
        _, remainder = feature_name.split("__", 1)
    else:
        remainder = feature_name

    categorical_prefixes = [
        "employment_type_",
        "product_category_",
        "customer_segment_",
        "location_",
    ]
    for prefix in categorical_prefixes:
        if remainder.startswith(prefix):
            label = prefix[:-1].replace("_", " ")
            value = remainder[len(prefix):]
            return f"{label}: {value}"

    return remainder.replace("_", " ")


def describe_contribution(contribution: float) -> str:
    """Summarize whether a contribution pushed risk up or down."""
    if contribution > 0:
        return "increased predicted default risk"
    if contribution < 0:
        return "decreased predicted default risk"
    return "had minimal impact on predicted default risk"


def humanize_risk_factors(
    top_risk_factors: List[List[Dict[str, float]]],
) -> List[List[Dict[str, Any]]]:
    """Add reviewer-friendly labels and text summaries to SHAP factors."""
    humanized: List[List[Dict[str, Any]]] = []

    for factors in top_risk_factors:
        readable_factors: List[Dict[str, Any]] = []
        for factor in factors:
            contribution = float(factor["contribution"])
            readable_factors.append(
                {
                    **factor,
                    "label": humanize_feature_name(str(factor["feature"])),
                    "effect": describe_contribution(contribution),
                }
            )
        humanized.append(readable_factors)

    return humanized
