import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from typing import Dict, Any
from zenml import step


@step
def validator(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    validation_metrics: Dict[str, float],
    min_precision: float = 0.8,
    min_recall: float = 0.7,
    auto_approve_threshold: float = 0.30,
) -> Dict[str, Any]:
    """
    Evaluate the trained model once on the untouched test set.

    Args:
        model: Trained classifier.
        X_test: Held-out test features.
        y_test: Held-out test labels.
        validation_metrics: Metrics from validation, including selected threshold.
        min_precision: Required default-class precision.
        min_recall: Required default-class recall.
        auto_approve_threshold: Maximum predicted default probability for automatic approval.

    Returns:
        Test-set validation report with metrics and approval status.
    """
    threshold = validation_metrics.get("selected_threshold")
    if threshold is None:
        raise ValueError("validation_metrics must include 'selected_threshold'")

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))

    auto_approve_mask = y_proba < auto_approve_threshold
    auto_deny_mask = y_proba >= threshold
    human_review_mask = ~(auto_approve_mask | auto_deny_mask)

    def band_report(mask: np.ndarray) -> Dict[str, Any]:
        count = int(mask.sum())
        if count == 0:
            return {
                "count": 0,
                "coverage": 0.0,
                "default_rate": None,
            }
        return {
            "count": count,
            "coverage": float(count / len(y_test)),
            "default_rate": float(y_test[mask].mean()),
        }

    report = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": precision,
        "recall": recall,
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "brier_score": float(brier_score_loss(y_test, y_proba)),
        "selected_threshold": float(threshold),
        "approval_coverage": float(np.mean(y_pred == 0)),
        "predicted_default_rate": float(np.mean(y_pred == 1)),
        "operating_policy": {
            "auto_approve_threshold": float(auto_approve_threshold),
            "auto_deny_threshold": float(threshold),
            "auto_approve": band_report(auto_approve_mask),
            "human_review": band_report(human_review_mask),
            "auto_deny": band_report(auto_deny_mask),
        },
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "meets_precision_target": bool(precision >= min_precision),
        "meets_recall_target": bool(recall >= min_recall),
    }
    report["approved_for_registry"] = bool(
        report["meets_precision_target"] and report["meets_recall_target"]
    )

    return report
