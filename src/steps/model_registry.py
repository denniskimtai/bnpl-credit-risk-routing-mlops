import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from zenml import step


@step
def model_registry(
    model: Any,
    feature_names: List[str],
    training_metrics: Dict[str, Any],
    validation_metrics: Dict[str, Any],
    test_report: Dict[str, Any],
    fairness_report: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Create a registry record for the trained model and its validation evidence.

    This step does not promote models blindly. If the strict validation gate fails,
    the model is recorded as a candidate routing baseline instead of production.
    """
    model_name = validation_metrics.get("model_name", type(model).__name__)
    approved_for_registry = bool(test_report.get("approved_for_registry", False))
    registry_status = "production_candidate" if approved_for_registry else "candidate_routing_baseline"

    evidence = {
        "model_name": model_name,
        "model_type": type(model).__name__,
        "feature_names": feature_names,
        "training_metrics": training_metrics,
        "validation_metrics": validation_metrics,
        "test_report": test_report,
        "fairness_report": fairness_report,
        "registry_status": registry_status,
    }
    registry_id = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]

    return {
        "registry_id": registry_id,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "model_type": type(model).__name__,
        "registry_status": registry_status,
        "approved_for_registry": approved_for_registry,
        "feature_count": len(feature_names),
        "selected_threshold": validation_metrics.get("selected_threshold"),
        "test_precision": test_report.get("precision"),
        "test_recall": test_report.get("recall"),
        "test_pr_auc": test_report.get("pr_auc"),
        "fairness_report": fairness_report,
        "operating_policy": test_report.get("operating_policy"),
    }
