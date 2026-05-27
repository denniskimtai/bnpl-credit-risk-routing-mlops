import os
import sys
sys.path.append(os.path.dirname(__file__))

from steps.data_loader import data_loader
from steps.feature_engineer import feature_engineer
from steps.train_prep import train_prep
from steps.trainer import trainer
from steps.calibrator import calibrator
from steps.fairness_report import fairness_report
from steps.validator import validator
from steps.model_registry import model_registry
from steps.deployment_decision import deployment_decision
from steps.predictor import predictor
from steps.monitoring_plan import monitoring_plan
from steps.human_review import human_review_integration
from steps.artifact_persistence import persist_artifacts

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv")

    df, validation_report = data_loader.entrypoint(data_path=data_path)
    X, y, preprocessor, input_feature_names = feature_engineer.entrypoint(df=df)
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
    ) = train_prep.entrypoint(
        X=X,
        y=y,
        preprocessor=preprocessor,
        split_strategy="chronological",
        date_series=df["transaction_date"],
    )
    model, training_metrics, validation_metrics = trainer.entrypoint(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_weights=class_weights,
    )
    calibrated_model, calibration_report, calibrated_validation_metrics = calibrator.entrypoint(
        model=model,
        X_val=X_val,
        y_val=y_val,
        validation_metrics=validation_metrics,
    )
    test_report = validator.entrypoint(
        model=calibrated_model,
        X_test=X_test,
        y_test=y_test,
        validation_metrics=calibrated_validation_metrics,
    )
    fairness_summary = fairness_report.entrypoint(
        model=calibrated_model,
        preprocessor=fitted_preprocessor,
        raw_test_features=X.loc[X_test.index],
        y_test=y_test,
        validation_metrics=calibrated_validation_metrics,
    )
    registry_record = model_registry.entrypoint(
        model=calibrated_model,
        feature_names=feature_names,
        training_metrics=training_metrics,
        validation_metrics=calibrated_validation_metrics,
        test_report=test_report,
        fairness_report=fairness_summary,
    )
    deployment_plan = deployment_decision.entrypoint(registry_record=registry_record)
    monitoring_contract = monitoring_plan.entrypoint(
        registry_record=registry_record,
        deployment_plan=deployment_plan,
        feature_names=feature_names,
        data_validation_report=validation_report,
    )
    human_review_contract = human_review_integration.entrypoint(
        deployment_plan=deployment_plan,
        monitoring_plan=monitoring_contract,
    )
    artifact_package = persist_artifacts.entrypoint(
        model=calibrated_model,
        preprocessor=fitted_preprocessor,
        feature_names=feature_names,
        registry_record=registry_record,
        deployment_plan=deployment_plan,
        monitoring_contract=monitoring_contract,
        human_review_contract=human_review_contract,
        fairness_report=fairness_summary,
    )
    sample_predictions = predictor.entrypoint(
        model=calibrated_model,
        preprocessor=fitted_preprocessor,
        application=X.loc[X_test.head(5).index],
        deployment_plan=deployment_plan,
        feature_names=feature_names,
    )

    print("Train/val/test split complete (chronological)")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train class counts: {class_counts}")
    print(f"class weights: {class_weights}")
    print("Stage 4 training complete")
    print(f"training metrics: {training_metrics}")
    print(f"validation metrics: {validation_metrics}")
    print("Probability calibration complete")
    print(f"calibration report: {calibration_report}")
    print(f"calibrated validation metrics: {calibrated_validation_metrics}")
    print("Stage 5 holdout validation complete")
    print(f"test report: {test_report}")
    print("Fairness evaluation complete")
    print(f"fairness summary: {fairness_summary}")
    print("Stage 6 registry record complete")
    print(f"registry record: {registry_record}")
    print("Stage 7 deployment decision complete")
    print(f"deployment plan: {deployment_plan}")
    print("Stage 9 monitoring plan complete")
    print(f"monitoring contract: {monitoring_contract}")
    print("Stage 10 human review integration complete")
    print(f"human review contract: {human_review_contract}")
    print("Artifact persistence complete")
    print(f"artifact package: {artifact_package}")
    print("Stage 8 inference routing complete")
    print(f"sample predictions: {sample_predictions}")
