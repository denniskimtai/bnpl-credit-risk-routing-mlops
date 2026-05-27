from typing import Any, Dict, Tuple

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from zenml import step

from steps.trainer import choose_threshold, compute_metrics


@step
def calibrator(
    model: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    validation_metrics: Dict[str, float],
    min_precision: float = 0.8,
    method: str = "isotonic",
    random_state: int = 42,
) -> Tuple[Any, Dict[str, float], Dict[str, float]]:
    """
    Calibrate model probabilities and choose a calibrated operating threshold.

    The validation fold is split internally so calibration and threshold
    selection are not performed on the exact same rows.
    """
    X_calib, X_threshold, y_calib, y_threshold = train_test_split(
        X_val,
        y_val,
        test_size=0.5,
        stratify=y_val,
        random_state=random_state,
    )

    try:
        from sklearn.frozen import FrozenEstimator

        calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(model),
            method=method,
            cv=None,
        )
    except ImportError:
        calibrated_model = CalibratedClassifierCV(
            estimator=model,
            method=method,
            cv="prefit",
        )

    uncalibrated_calib_proba = model.predict_proba(X_calib)[:, 1]
    calibrated_model.fit(X_calib, y_calib)
    calibrated_calib_proba = calibrated_model.predict_proba(X_calib)[:, 1]
    calibrated_threshold_proba = calibrated_model.predict_proba(X_threshold)[:, 1]

    threshold_record = choose_threshold(
        y_threshold,
        calibrated_threshold_proba,
        min_precision=min_precision,
    )
    calibrated_validation_metrics = compute_metrics(
        y_threshold,
        calibrated_threshold_proba,
        threshold=threshold_record["threshold"],
    )

    model_name = validation_metrics.get("model_name", type(model).__name__)
    calibrated_validation_metrics["model_name"] = f"{model_name}_calibrated"
    calibrated_validation_metrics["base_model_name"] = model_name

    calibration_report = {
        "calibration_method": method,
        "calibration_rows": int(len(X_calib)),
        "threshold_selection_rows": int(len(X_threshold)),
        "brier_before_calibration": float(brier_score_loss(y_calib, uncalibrated_calib_proba)),
        "brier_after_calibration": float(brier_score_loss(y_calib, calibrated_calib_proba)),
        "selected_threshold": calibrated_validation_metrics["selected_threshold"],
    }

    return calibrated_model, calibration_report, calibrated_validation_metrics
