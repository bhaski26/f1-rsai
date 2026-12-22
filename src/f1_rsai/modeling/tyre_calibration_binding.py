"""Bind calibration observations to frozen hierarchical predictions."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_calibration_artifact import (
    TyreCalibrationArtifact,
    TyreCalibrationArtifactBuilder,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreCalibrationDataset,
    TyreCalibrationObservation,
    TyreUncertaintyConfig,
)


@dataclass(frozen=True, slots=True)
class TyreCalibrationTarget:
    """Observed calibration outcome without caller-supplied prediction."""

    season: int
    round_number: int
    stint_number: int
    race_lap: int

    request: TyreHierarchyInferenceRequest

    observed_degradation_seconds: float

    def __post_init__(self) -> None:
        validate_integer("season", self.season, minimum=1950)

        validate_integer(
            "round_number",
            self.round_number,
            minimum=1,
        )

        validate_integer(
            "stint_number",
            self.stint_number,
            minimum=1,
        )

        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_finite_number(
            "observed_degradation_seconds",
            self.observed_degradation_seconds,
        )

    def payload(self) -> dict[str, object]:
        return {
            "season": self.season,
            "round_number": self.round_number,
            "stint_number": self.stint_number,
            "race_lap": self.race_lap,
            "request": self.request.payload(),
            "observed_degradation_seconds": (self.observed_degradation_seconds),
        }


class TyreBoundCalibrationBuilder:
    """Construct calibration residuals from actual frozen inference."""

    def __init__(
        self,
        inference: TyreHierarchyInferenceEngine,
        *,
        configuration: TyreUncertaintyConfig | None = None,
    ) -> None:
        self.inference = inference

        self.configuration = configuration if configuration is not None else TyreUncertaintyConfig()

    def build_dataset(
        self,
        targets: tuple[TyreCalibrationTarget, ...],
        *,
        training_races: tuple[tuple[int, int], ...],
    ) -> TyreCalibrationDataset:
        model_fingerprint = self.inference.artifact.model_fingerprint

        observations: list[TyreCalibrationObservation] = []

        ordered = tuple(
            sorted(
                targets,
                key=lambda target: (
                    target.season,
                    target.round_number,
                    target.request.driver_id,
                    target.stint_number,
                    target.race_lap,
                ),
            )
        )

        source_fingerprint = degradation_fingerprint(
            {
                "schema_version": 1,
                "inference_artifact_fingerprint": (self.inference.artifact.fingerprint()),
                "targets": [target.payload() for target in ordered],
            }
        )

        for target in ordered:
            prediction = self.inference.predict(target.request)

            observations.append(
                TyreCalibrationObservation(
                    season=target.season,
                    round_number=target.round_number,
                    driver_id=target.request.driver_id,
                    stint_number=target.stint_number,
                    race_lap=target.race_lap,
                    compound=target.request.compound,
                    observed_degradation_seconds=(target.observed_degradation_seconds),
                    predicted_degradation_seconds=(prediction.degradation_seconds),
                    model_fingerprint=model_fingerprint,
                )
            )

        return TyreCalibrationDataset(
            model_fingerprint=model_fingerprint,
            source_dataset_fingerprint=source_fingerprint,
            training_races=training_races,
            observations=tuple(
                sorted(
                    observations,
                    key=lambda observation: observation.row_key,
                )
            ),
        )

    def build(
        self,
        targets: tuple[TyreCalibrationTarget, ...],
        *,
        training_races: tuple[tuple[int, int], ...],
    ) -> TyreCalibrationArtifact:
        dataset = self.build_dataset(
            targets,
            training_races=training_races,
        )

        return TyreCalibrationArtifactBuilder(self.configuration).build(
            dataset,
            inference_artifact_fingerprint=(self.inference.artifact.fingerprint()),
            model_fingerprint=(self.inference.artifact.model_fingerprint),
        )
