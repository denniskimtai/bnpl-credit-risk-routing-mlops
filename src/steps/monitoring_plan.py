from typing import Any, Dict, List

from zenml import step


@step
def monitoring_plan(
    registry_record: Dict[str, Any],
    deployment_plan: Dict[str, Any],
    feature_names: List[str],
    data_validation_report: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Define production monitoring controls for model, data, and decision policy.

    This is a control-plane artifact: live metric collection begins once the
    model is connected to serving logs and repayment outcomes.
    """
    deployment_mode = deployment_plan.get("deployment_mode")
    is_shadow_or_review = deployment_mode == "shadow_or_review_routing"

    alert_thresholds = {
        "score_distribution_psi": 0.10,
        "feature_drift_psi": 0.10,
        "approval_rate_relative_change": 0.20,
        "auto_approve_default_rate": 0.10,
        "auto_deny_default_rate_minimum": 0.70,
        "calibration_brier_score_increase": 0.05,
    }

    monitored_metrics = [
        "prediction_count",
        "score_distribution",
        "decision_band_distribution",
        "approval_rate",
        "human_review_rate",
        "auto_deny_rate",
        "feature_missing_rate",
        "feature_drift_psi",
        "score_drift_psi",
        "manual_override_rate",
        "eventual_default_rate_by_band",
        "precision_recall_after_outcomes_mature",
        "brier_score_after_outcomes_mature",
    ]

    retraining_triggers = [
        "score_distribution_psi >= 0.10",
        "any_key_feature_psi >= 0.10",
        "auto_approve_default_rate >= 0.10",
        "auto_deny_default_rate < 0.70",
        "approval_rate_relative_change >= 0.20",
        "outcome_matured_precision_or_recall_below_policy",
    ]

    return {
        "monitoring_status": "required_before_live_rollout",
        "deployment_mode": deployment_mode,
        "registry_id": registry_record.get("registry_id"),
        "model_name": registry_record.get("model_name"),
        "feature_count": len(feature_names),
        "training_rows": data_validation_report.get("total_rows"),
        "monitored_metrics": monitored_metrics,
        "alert_thresholds": alert_thresholds,
        "retraining_triggers": retraining_triggers,
        "minimum_logging_fields": [
            "registry_id",
            "model_name",
            "application_id",
            "prediction_timestamp",
            "input_feature_snapshot",
            "probability_default",
            "decision_band",
            "reviewer_decision",
            "manual_override_reason",
            "repayment_outcome",
            "outcome_observed_at",
        ],
        "requires_outcome_join": True,
        "shadow_mode_required": is_shadow_or_review,
    }
