import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
from sklearn.compose import ColumnTransformer
from zenml import step


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON metadata with stable formatting."""
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


@step
def persist_artifacts(
    model: Any,
    preprocessor: ColumnTransformer,
    feature_names: List[str],
    registry_record: Dict[str, Any],
    deployment_plan: Dict[str, Any],
    monitoring_contract: Dict[str, Any],
    human_review_contract: Dict[str, Any],
    fairness_report: Dict[str, Any],
    artifact_root: str = "artifacts/model_packages",
) -> Dict[str, Any]:
    """
    Persist model artifacts and control-plane metadata as a versioned package.
    """
    registry_id = registry_record.get("registry_id")
    if not registry_id:
        raise ValueError("registry_record must include a registry_id")

    package_dir = Path(artifact_root) / str(registry_id)
    package_dir.mkdir(parents=True, exist_ok=True)

    model_path = package_dir / "model.joblib"
    preprocessor_path = package_dir / "preprocessor.joblib"
    feature_names_path = package_dir / "feature_names.json"
    registry_path = package_dir / "registry_record.json"
    deployment_path = package_dir / "deployment_plan.json"
    monitoring_path = package_dir / "monitoring_contract.json"
    human_review_path = package_dir / "human_review_contract.json"
    fairness_path = package_dir / "fairness_report.json"
    manifest_path = package_dir / "manifest.json"

    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    write_json(feature_names_path, {"feature_names": feature_names})
    write_json(registry_path, registry_record)
    write_json(deployment_path, deployment_plan)
    write_json(monitoring_path, monitoring_contract)
    write_json(human_review_path, human_review_contract)
    write_json(fairness_path, fairness_report)

    manifest = {
        "registry_id": registry_id,
        "model_name": registry_record.get("model_name"),
        "model_type": registry_record.get("model_type"),
        "registry_status": registry_record.get("registry_status"),
        "deployment_mode": deployment_plan.get("deployment_mode"),
        "can_auto_decide": deployment_plan.get("can_auto_decide"),
        "package_dir": str(package_dir),
        "files": {
            "model": str(model_path),
            "preprocessor": str(preprocessor_path),
            "feature_names": str(feature_names_path),
            "registry_record": str(registry_path),
            "deployment_plan": str(deployment_path),
            "monitoring_contract": str(monitoring_path),
            "human_review_contract": str(human_review_path),
            "fairness_report": str(fairness_path),
        },
    }
    write_json(manifest_path, manifest)

    return {
        "registry_id": registry_id,
        "package_dir": str(package_dir),
        "manifest_path": str(manifest_path),
        "model_path": str(model_path),
        "preprocessor_path": str(preprocessor_path),
        "artifact_count": len(manifest["files"]) + 1,
    }
