import pandas as pd
import numpy as np
from typing import Dict, Tuple, Any
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from zenml import step


def compute_metrics(y_true: pd.Series, y_proba: np.ndarray, threshold: float) -> Dict[str, float]:
    """Compute binary classification metrics at a fixed threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
        "selected_threshold": float(threshold),
    }


def choose_threshold(y_true: pd.Series, y_proba: np.ndarray, min_precision: float = 0.8) -> Dict[str, float]:
    """Search thresholds to maximize recall while maintaining minimum precision."""
    thresholds = np.linspace(0.0, 1.0, 201)
    best = None

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        record = {
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

        if precision >= min_precision:
            if best is None or recall > best["recall"] or (recall == best["recall"] and f1 > best["f1"]):
                best = record

    if best is None:
        best = {
            "threshold": 0.5,
            "precision": float(precision_score(y_true, (y_proba >= 0.5).astype(int), zero_division=0)),
            "recall": float(recall_score(y_true, (y_proba >= 0.5).astype(int), zero_division=0)),
            "f1": float(f1_score(y_true, (y_proba >= 0.5).astype(int), zero_division=0)),
        }

    return best


def candidate_models(class_weights: Dict[str, float]) -> Dict[str, Any]:
    """Return a compact set of baseline classifiers for model selection."""
    parsed_weights = {int(k): v for k, v in class_weights.items()}
    models = {
        "logistic_regression": LogisticRegression(
            solver="liblinear",
            class_weight=parsed_weights,
            max_iter=1000,
            random_state=42,
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            class_weight=parsed_weights,
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost_weighted"] = XGBClassifier(
            n_estimators=500,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=class_weights["1"] / class_weights["0"],
            random_state=42,
        )
    except ImportError:
        pass

    return models


@step
def trainer(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    class_weights: Dict[str, float],
    min_precision: float = 0.8,
) -> Tuple[LogisticRegression, Dict[str, float], Dict[str, float]]:
    """
    Train a logistic regression model and find an operating threshold.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        class_weights: Balanced class weights.
        min_precision: Minimum precision target for threshold selection.

    Returns:
    model, training_metrics, validation_metrics
    """
    best_model = None
    best_training_metrics = None
    best_validation_metrics = None

    for model_name, model in candidate_models(class_weights).items():
        model.fit(X_train, y_train)

        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_val_proba = model.predict_proba(X_val)[:, 1]

        validation_threshold = choose_threshold(y_val, y_val_proba, min_precision=min_precision)
        training_metrics = compute_metrics(y_train, y_train_proba, threshold=0.5)
        validation_metrics = compute_metrics(
            y_val,
            y_val_proba,
            threshold=validation_threshold["threshold"],
        )
        training_metrics["model_name"] = model_name
        validation_metrics["model_name"] = model_name

        if (
            best_validation_metrics is None
            or validation_metrics["recall"] > best_validation_metrics["recall"]
            or (
                validation_metrics["recall"] == best_validation_metrics["recall"]
                and validation_metrics["pr_auc"] > best_validation_metrics["pr_auc"]
            )
        ):
            best_model = model
            best_training_metrics = training_metrics
            best_validation_metrics = validation_metrics

    return best_model, best_training_metrics, best_validation_metrics
