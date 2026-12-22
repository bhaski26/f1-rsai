from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactError,
)
from f1_rsai.modeling.advanced_pace_artifact_store import (
    AdvancedPaceArtifactStore,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    AdvancedPacePredictionIntervals,
)


def _mapping(
    value: object,
    name: str,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AdvancedPaceArtifactError(f"Invalid artifact mapping: {name}.")

    return cast(
        dict[str, object],
        value,
    )


def _finite_number(
    value: object,
    name: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AdvancedPaceArtifactError(f"Invalid artifact number: {name}.")

    return float(value)


@dataclass(frozen=True, slots=True)
class AdvancedPaceArtifactPredictor:
    model: AdvancedPaceModel

    nominal_coverage: float

    interval_radius_seconds: float

    minimum_lap_time_seconds: float

    experiment_fingerprint: str

    manifest_fingerprint: str

    def __post_init__(self) -> None:
        if not self.model.fitted:
            raise AdvancedPaceArtifactError("Artifact predictor requires a fitted model.")

        if not (math.isfinite(self.nominal_coverage) and 0 < self.nominal_coverage < 1):
            raise AdvancedPaceArtifactError("Invalid artifact prediction coverage.")

        if not math.isfinite(self.interval_radius_seconds) or self.interval_radius_seconds < 0:
            raise AdvancedPaceArtifactError("Invalid artifact prediction radius.")

        if not math.isfinite(self.minimum_lap_time_seconds) or self.minimum_lap_time_seconds <= 0:
            raise AdvancedPaceArtifactError("Invalid artifact prediction floor.")

    def predict(
        self,
        features: pd.DataFrame,
    ) -> AdvancedPacePredictionIntervals:
        point = self.model.predict(features)

        lower = np.maximum(
            point - self.interval_radius_seconds,
            np.minimum(
                point,
                self.minimum_lap_time_seconds,
            ),
        )

        upper = point + self.interval_radius_seconds

        return AdvancedPacePredictionIntervals(
            point=point,
            lower=lower,
            upper=upper,
            nominal_coverage=self.nominal_coverage,
        )


def load_artifact_predictor(
    store: AdvancedPaceArtifactStore,
    experiment_fingerprint: str,
    *,
    trusted: bool = False,
    expected_manifest_fingerprint: str,
) -> AdvancedPaceArtifactPredictor:
    stored = store.load(experiment_fingerprint)

    if stored.manifest.fingerprint != expected_manifest_fingerprint:
        raise AdvancedPaceArtifactError("Artifact predictor manifest mismatch.")

    evaluation = _mapping(
        stored.report.get("evaluation"),
        "evaluation",
    )

    configuration = _mapping(
        evaluation.get("configuration"),
        "evaluation configuration",
    )

    uncertainty = _mapping(
        configuration.get("uncertainty"),
        "uncertainty configuration",
    )

    candidates = evaluation.get("candidates")

    if not isinstance(candidates, list):
        raise AdvancedPaceArtifactError("Invalid artifact candidate inventory.")

    matching = []

    for raw_candidate in candidates:
        candidate = _mapping(
            raw_candidate,
            "candidate",
        )

        if candidate.get("kind") == stored.manifest.champion_kind:
            matching.append(candidate)

    if len(matching) != 1:
        raise AdvancedPaceArtifactError("Artifact champion calibration is ambiguous.")

    calibration = _mapping(
        matching[0].get("calibration"),
        "champion calibration",
    )

    if (
        calibration.get("model_configuration_fingerprint")
        != stored.manifest.champion_configuration_fingerprint
    ):
        raise AdvancedPaceArtifactError("Artifact calibration model mismatch.")

    if calibration.get("source_dataset_fingerprint") != stored.manifest.source_dataset_fingerprint:
        raise AdvancedPaceArtifactError("Artifact calibration source mismatch.")

    coverage = _finite_number(
        calibration.get("nominal_coverage"),
        "nominal coverage",
    )

    configured_coverage = _finite_number(
        uncertainty.get("coverage"),
        "configured coverage",
    )

    if coverage != configured_coverage:
        raise AdvancedPaceArtifactError("Artifact calibration coverage mismatch.")

    radius = _finite_number(
        calibration.get("interval_radius_seconds"),
        "interval radius",
    )

    floor = _finite_number(
        uncertainty.get("minimum_lap_time_seconds"),
        "minimum lap time",
    )

    model = store.load_trusted_model(
        experiment_fingerprint,
        trusted=trusted,
        expected_manifest_fingerprint=(expected_manifest_fingerprint),
    )

    if (
        calibration.get("model_training_partition_fingerprint")
        != model.fit_summary.training_partition_fingerprint
    ):
        raise AdvancedPaceArtifactError("Artifact calibration training mismatch.")

    return AdvancedPaceArtifactPredictor(
        model=model,
        nominal_coverage=coverage,
        interval_radius_seconds=radius,
        minimum_lap_time_seconds=floor,
        experiment_fingerprint=experiment_fingerprint,
        manifest_fingerprint=(expected_manifest_fingerprint),
    )
