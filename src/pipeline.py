from zenml import pipeline
from steps.data_loader import data_loader
from steps.feature_engineer import feature_engineer
from steps.train_prep import train_prep
from steps.trainer import trainer
from steps.calibrator import calibrator
from steps.fairness_report import fairness_report
from steps.validator import validator
from steps.model_registry import model_registry
from steps.deployment_decision import deployment_decision
from steps.monitoring_plan import monitoring_plan
from steps.human_review import human_review_integration
from steps.artifact_persistence import persist_artifacts

@pipeline
def bnpl_training_pipeline(data_path: str):
    """ZenML pipeline for BNPL data prep and baseline model training."""
    df, validation_report = data_loader(data_path=data_path)
    X, y, preprocessor, input_feature_names = feature_engineer(df=df)
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        fitted_preprocessor,
        feature_names,
        class_counts,
        class_weights,
    ) = train_prep(
        X=X,
        y=y,
        preprocessor=preprocessor,
        split_strategy="chronological",
        date_series=df["transaction_date"],
    )
    model, training_metrics, validation_metrics = trainer(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_weights=class_weights,
    )
    calibrated_model, calibration_report, calibrated_validation_metrics = calibrator(
        model=model,
        X_val=X_val,
        y_val=y_val,
        validation_metrics=validation_metrics,
    )
    raw_test_features = X.loc[X_test.index]
    test_report = validator(
        model=calibrated_model,
        X_test=X_test,
        y_test=y_test,
        validation_metrics=calibrated_validation_metrics,
    )
    fairness_summary = fairness_report(
        model=calibrated_model,
        preprocessor=fitted_preprocessor,
        raw_test_features=raw_test_features,
        y_test=y_test,
        validation_metrics=calibrated_validation_metrics,
    )
    registry_record = model_registry(
        model=calibrated_model,
        feature_names=feature_names,
        training_metrics=training_metrics,
        validation_metrics=calibrated_validation_metrics,
        test_report=test_report,
        fairness_report=fairness_summary,
    )
    deployment_plan = deployment_decision(registry_record=registry_record)
    monitoring_contract = monitoring_plan(
        registry_record=registry_record,
        deployment_plan=deployment_plan,
        feature_names=feature_names,
        data_validation_report=validation_report,
    )
    human_review_contract = human_review_integration(
        deployment_plan=deployment_plan,
        monitoring_plan=monitoring_contract,
    )
    persist_artifacts(
        model=calibrated_model,
        preprocessor=fitted_preprocessor,
        feature_names=feature_names,
        registry_record=registry_record,
        deployment_plan=deployment_plan,
        monitoring_contract=monitoring_contract,
        human_review_contract=human_review_contract,
        fairness_report=fairness_summary,
    )


if __name__ == "__main__":
    import os

    data_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv",
    )

    bnpl_training_pipeline(data_path=data_path)
