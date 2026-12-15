from __future__ import annotations

import hashlib
import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

from f1_rsai.features.schemas import (
    RACE_PACE_FEATURE_SCHEMA_VERSION,
    RACE_PACE_NUMERIC_FEATURE_COLUMNS,
)
from f1_rsai.modeling.baselines import BaselineRacePaceModel
from f1_rsai.modeling.training import RacePaceRegressor

MODEL_ARTIFACT_VERSION = "1.0.0"
MODEL_FILE_NAME = "model.joblib"
MANIFEST_FILE_NAME = "manifest.json"

RacePaceModel = BaselineRacePaceModel | RacePaceRegressor


class ModelPersistenceError(ValueError):
    """Raised when a model artifact violates its contract."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def save_model(
    model: RacePaceModel,
    output_dir: str | Path,
    *,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(
        model,
        (BaselineRacePaceModel, RacePaceRegressor),
    ):
        raise ModelPersistenceError("Unsupported model type.")

    if not model._fitted:
        raise ModelPersistenceError("Cannot persist an unfitted model.")

    destination = Path(output_dir)

    temporary = destination.with_name(f".{destination.name}.tmp")

    if destination.exists() or temporary.exists():
        raise ModelPersistenceError("Model artifact destination already exists.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary.mkdir()

    try:
        model_path = temporary / MODEL_FILE_NAME

        joblib.dump(model, model_path, compress=3)

        manifest: dict[str, Any] = {
            "artifact_version": MODEL_ARTIFACT_VERSION,
            "model_name": model.kind.value,
            "model_class": type(model).__name__,
            "feature_schema_version": (RACE_PACE_FEATURE_SCHEMA_VERSION),
            "feature_names": list(RACE_PACE_NUMERIC_FEATURE_COLUMNS),
            "model_file": MODEL_FILE_NAME,
            "model_sha256": _sha256(model_path),
            "created_at": datetime.now(UTC).isoformat(),
            "runtime_versions": _runtime_versions(),
            "metadata": metadata,
        }

        (temporary / MANIFEST_FILE_NAME).write_text(
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.rename(destination)

    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return manifest


def load_model(
    artifact_dir: str | Path,
    *,
    trusted: bool = False,
) -> RacePaceModel:
    if not trusted:
        raise ModelPersistenceError("Only explicitly trusted model artifacts may be loaded.")

    directory = Path(artifact_dir)

    manifest_path = directory / MANIFEST_FILE_NAME
    model_path = directory / MODEL_FILE_NAME

    if not manifest_path.is_file() or not model_path.is_file():
        raise ModelPersistenceError("Model artifact files are missing.")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelPersistenceError("Invalid model manifest.") from exc

    if not isinstance(manifest, dict):
        raise ModelPersistenceError("Manifest must be a JSON object.")

    expected = {
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "feature_schema_version": (RACE_PACE_FEATURE_SCHEMA_VERSION),
        "feature_names": list(RACE_PACE_NUMERIC_FEATURE_COLUMNS),
        "model_file": MODEL_FILE_NAME,
        "runtime_versions": _runtime_versions(),
    }

    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ModelPersistenceError(f"Incompatible model manifest field: {key}")

    if manifest.get("model_sha256") != _sha256(model_path):
        raise ModelPersistenceError("Model checksum mismatch.")

    model = joblib.load(model_path)

    if not isinstance(
        model,
        (BaselineRacePaceModel, RacePaceRegressor),
    ):
        raise ModelPersistenceError("Unexpected serialized model type.")

    if not model._fitted:
        raise ModelPersistenceError("Serialized model is not fitted.")

    if manifest.get("model_name") != model.kind.value:
        raise ModelPersistenceError("Serialized model name mismatch.")

    if manifest.get("model_class") != type(model).__name__:
        raise ModelPersistenceError("Serialized model class mismatch.")

    return model
