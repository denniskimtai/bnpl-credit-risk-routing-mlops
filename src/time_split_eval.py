import os
import sys
from typing import Dict, Tuple

import pandas as pd

sys.path.append(os.path.dirname(__file__))

from steps.data_loader import data_loader
from steps.feature_engineer import feature_engineer, build_preprocessor
from steps.trainer import trainer
from steps.calibrator import calibrator
from steps.validator import validator
from steps.fairness_report import fairness_report


def chronological_split(
    df: pd.DataFrame,
    date_column: str = "transaction_date",
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by ascending event date so validation/test are later in time."""
    sorted_df = df.copy()
    sorted_df[date_column] = pd.to_datetime(sorted_df[date_column], errors="raise")
    sorted_df = sorted_df.sort_values([date_column, "user_id"]).reset_index(drop=True)

    n_rows = len(sorted_df)
    train_end = int(n_rows * train_fraction)
    val_end = int(n_rows * (train_fraction + val_fraction))

    train_df = sorted_df.iloc[:train_end].copy()
    val_df = sorted_df.iloc[train_end:val_end].copy()
    test_df = sorted_df.iloc[val_end:].copy()

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("Chronological split created an empty partition")

    return train_df, val_df, test_df


def fit_transform_partitions(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "default_flag",
) -> Dict[str, object]:
    """Build train/val/test matrices using train-only preprocessing fit."""
    X_train_raw, y_train, preprocessor, _ = feature_engineer.entrypoint(df=train_df, target_col=target_col)
    X_val_raw, y_val, _, _ = feature_engineer.entrypoint(df=val_df, target_col=target_col)
    X_test_raw, y_test, _, _ = feature_engineer.entrypoint(df=test_df, target_col=target_col)

    X_train_processed = preprocessor.fit_transform(X_train_raw)
    X_val_processed = preprocessor.transform(X_val_raw)
    X_test_processed = preprocessor.transform(X_test_raw)
    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train_raw.index)
    X_val = pd.DataFrame(X_val_processed, columns=feature_names, index=X_val_raw.index)
    X_test = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test_raw.index)

    class_counts = y_train.value_counts().sort_index().to_dict()
    total = len(y_train)
    classes = sorted(class_counts.keys())
    class_weights = {
        str(label): float(total / (len(classes) * class_counts[label]))
        for label in classes
    }

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "raw_test_features": X_test_raw,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "class_counts": class_counts,
        "class_weights": class_weights,
    }


def print_partition_summary(name: str, frame: pd.DataFrame) -> None:
    print(f"{name}: rows={len(frame)} default_rate={frame['default_flag'].mean():.4f} "
          f"date_min={frame['transaction_date'].min()} date_max={frame['transaction_date'].max()}")


if __name__ == "__main__":
    data_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv",
    )

    df, validation_report = data_loader.entrypoint(data_path=data_path)
    train_df, val_df, test_df = chronological_split(df)
    partitions = fit_transform_partitions(train_df, val_df, test_df)

    model, training_metrics, validation_metrics = trainer.entrypoint(
        X_train=partitions["X_train"],
        y_train=partitions["y_train"],
        X_val=partitions["X_val"],
        y_val=partitions["y_val"],
        class_weights=partitions["class_weights"],
    )
    calibrated_model, calibration_report, calibrated_validation_metrics = calibrator.entrypoint(
        model=model,
        X_val=partitions["X_val"],
        y_val=partitions["y_val"],
        validation_metrics=validation_metrics,
    )
    test_report = validator.entrypoint(
        model=calibrated_model,
        X_test=partitions["X_test"],
        y_test=partitions["y_test"],
        validation_metrics=calibrated_validation_metrics,
    )
    fairness_summary = fairness_report.entrypoint(
        model=calibrated_model,
        preprocessor=partitions["preprocessor"],
        raw_test_features=partitions["raw_test_features"],
        y_test=partitions["y_test"],
        validation_metrics=calibrated_validation_metrics,
    )

    print("CHRONOLOGICAL SPLIT SUMMARY")
    print_partition_summary("Train", train_df)
    print_partition_summary("Validation", val_df)
    print_partition_summary("Test", test_df)
    print(f"class counts: {partitions['class_counts']}")
    print(f"class weights: {partitions['class_weights']}")
    print(f"training metrics: {training_metrics}")
    print(f"validation metrics: {validation_metrics}")
    print(f"calibration report: {calibration_report}")
    print(f"calibrated validation metrics: {calibrated_validation_metrics}")
    print(f"test report: {test_report}")
    print(f"fairness summary: {fairness_summary}")
