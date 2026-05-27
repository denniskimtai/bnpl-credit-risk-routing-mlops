from typing import Any, Dict

from zenml import step


@step
def deployment_decision(registry_record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Decide whether and how the registered model can be deployed.

    Production deployment is only allowed for strict registry-approved models.
    Candidate routing baselines are limited to shadow mode or human-review routing.
    """
    approved_for_registry = bool(registry_record.get("approved_for_registry", False))
    registry_status = registry_record.get("registry_status")

    if approved_for_registry and registry_status == "production_candidate":
        deployment_mode = "production_decision_service"
        can_auto_decide = True
        required_controls = [
            "online_monitoring",
            "rollback_plan",
            "human_appeal_process",
            "calibration_monitoring",
        ]
    else:
        deployment_mode = "shadow_or_review_routing"
        can_auto_decide = False
        required_controls = [
            "human_review_queue",
            "shadow_mode_logging",
            "manual_override_tracking",
            "post_decision_outcome_collection",
        ]

    return {
        "deployment_mode": deployment_mode,
        "can_auto_decide": can_auto_decide,
        "registry_id": registry_record.get("registry_id"),
        "model_name": registry_record.get("model_name"),
        "registry_status": registry_status,
        "selected_threshold": registry_record.get("selected_threshold"),
        "operating_policy": registry_record.get("operating_policy"),
        "required_controls": required_controls,
    }
