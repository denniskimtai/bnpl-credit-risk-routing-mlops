from typing import Any, Dict

from zenml import step


@step
def human_review_integration(
    deployment_plan: Dict[str, Any],
    monitoring_plan: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Define the human-in-the-loop review contract and feedback path.
    """
    operating_policy = deployment_plan.get("operating_policy") or {}
    human_review_band = operating_policy.get("human_review", {})

    return {
        "review_queue_status": "required",
        "deployment_mode": deployment_plan.get("deployment_mode"),
        "registry_id": deployment_plan.get("registry_id"),
        "human_review_coverage_estimate": human_review_band.get("coverage"),
        "human_review_default_rate_estimate": human_review_band.get("default_rate"),
        "queue_routing_rules": {
            "auto_approve": "log_and_optionally_sample_for_quality_review",
            "human_review": "send_to_credit_reviewer_queue",
            "auto_deny": "send_to_strict_review_or_deny_queue",
        },
        "reviewer_payload_fields": [
            "application_id",
            "customer_profile",
            "purchase_context",
            "probability_default",
            "decision_band",
            "top_risk_factors",
            "model_version",
            "policy_thresholds",
        ],
        "reviewer_actions": [
            "approve",
            "deny",
            "request_more_information",
            "override_model_band",
        ],
        "feedback_loop": {
            "capture_reviewer_decision": True,
            "capture_override_reason": True,
            "join_repayment_outcome": monitoring_plan.get("requires_outcome_join", True),
            "use_for_retraining_after_outcome_matures": True,
        },
        "minimum_controls": [
            "reviewer_audit_log",
            "override_reason_required",
            "policy_exception_tracking",
            "sampled_quality_review_for_auto_approved_cases",
        ],
    }
