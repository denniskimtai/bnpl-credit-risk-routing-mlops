from typing import Any, Dict, List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import precision_score, recall_score
from zenml import step


def summarize_group(
    frame: pd.DataFrame,
    group_column: str,
    threshold: float,
) -> List[Dict[str, Any]]:
    """Summarize decision behavior for each group value."""
    summaries: List[Dict[str, Any]] = []

    for group_value, group_df in frame.groupby(group_column, dropna=False):
        size = len(group_df)
        if size == 0:
            continue

        y_true = group_df["default_flag"]
        y_pred = group_df["predicted_default"]

        summaries.append(
            {
                "group": "missing" if pd.isna(group_value) else str(group_value),
                "count": int(size),
                "coverage": float(size / len(frame)),
                "approval_rate": float((y_pred == 0).mean()),
                "predicted_default_rate": float((y_pred == 1).mean()),
                "actual_default_rate": float(y_true.mean()),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "threshold": float(threshold),
            }
        )

    return summaries


def disparity_summary(group_rows: List[Dict[str, Any]], metric_name: str) -> Dict[str, Any]:
    """Compute simple disparity span across groups for one metric."""
    if not group_rows:
        return {
            "metric": metric_name,
            "min_group": None,
            "min_value": None,
            "max_group": None,
            "max_value": None,
            "span": None,
        }

    min_row = min(group_rows, key=lambda row: row[metric_name])
    max_row = max(group_rows, key=lambda row: row[metric_name])

    return {
        "metric": metric_name,
        "min_group": min_row["group"],
        "min_value": min_row[metric_name],
        "max_group": max_row["group"],
        "max_value": max_row[metric_name],
        "span": float(max_row[metric_name] - min_row[metric_name]),
    }


@step
def fairness_report(
    model: Any,
    preprocessor: ColumnTransformer,
    raw_test_features: pd.DataFrame,
    y_test: pd.Series,
    validation_metrics: Dict[str, float],
) -> Dict[str, Any]:
    """
    Evaluate group-level decision behavior on the holdout set.
    """
    threshold = validation_metrics.get("selected_threshold")
    if threshold is None:
        raise ValueError("validation_metrics must include 'selected_threshold'")

    scored = raw_test_features.copy()
    scored["default_flag"] = y_test

    age_bins = pd.cut(
        scored["age"],
        bins=[17, 24, 34, 44, 54, 64],
        labels=["18-24", "25-34", "35-44", "45-54", "55-64"],
    )
    scored["age_band"] = age_bins.astype(str)

    probabilities = model.predict_proba(preprocessor.transform(raw_test_features))[:, 1]
    scored["probability_default"] = probabilities
    scored["predicted_default"] = (scored["probability_default"] >= threshold).astype(int)

    group_columns = ["location", "employment_type", "customer_segment", "age_band"]
    group_reports: Dict[str, Any] = {}

    for group_column in group_columns:
        rows = summarize_group(scored, group_column=group_column, threshold=float(threshold))
        group_reports[group_column] = {
            "groups": rows,
            "approval_rate_span": disparity_summary(rows, "approval_rate"),
            "actual_default_rate_span": disparity_summary(rows, "actual_default_rate"),
            "predicted_default_rate_span": disparity_summary(rows, "predicted_default_rate"),
        }

    return {
        "threshold": float(threshold),
        "rows_evaluated": int(len(scored)),
        "group_reports": group_reports,
    }
