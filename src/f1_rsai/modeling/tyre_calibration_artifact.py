"""Persistent, reproducible tyre calibration evidence."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
)
from f1_rsai.modeling.tyre_uncertainty_calibration import (
    TyreUncertaintyCalibration,
    TyreUncertaintyCalibrator,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreCalibrationDataset,
    TyreUncertaintyConfig,
)

TYRE_CALIBRATION_ARTIFACT_VERSION = 1


@dataclass(frozen=True, slots=True)
class TyreCalibrationArtifact:
    """Bind calibration evidence to an immutable inference artifact."""

    inference_artifact_fingerprint: str
    dataset: TyreCalibrationDataset
    configuration: TyreUncertaintyConfig
    calibration: TyreUncertaintyCalibration

    def __post_init__(self) -> None:
        validate_digest(
            "inference_artifact_fingerprint",
            self.inference_artifact_fingerprint,
        )

        if self.calibration.model_fingerprint != self.dataset.model_fingerprint:
            raise TyreDegradationError("Calibration model fingerprint mismatch.")

        if self.calibration.calibration_dataset_fingerprint != self.dataset.fingerprint():
            raise TyreDegradationError("Calibration dataset fingerprint mismatch.")

        if self.calibration.configuration != self.configuration:
            raise TyreDegradationError("Calibration configuration mismatch.")

        reconstructed = TyreUncertaintyCalibrator(self.configuration).fit(self.dataset)

        if reconstructed != self.calibration:
            raise TyreDegradationError("Calibration evidence does not reproduce the result.")

    @property
    def model_fingerprint(self) -> str:
        return self.dataset.model_fingerprint

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": TYRE_CALIBRATION_ARTIFACT_VERSION,
            "inference_artifact_fingerprint": (self.inference_artifact_fingerprint),
            "model_fingerprint": self.model_fingerprint,
            "dataset": self.dataset.payload(),
            "configuration": self.configuration.payload(),
            "calibration": self.calibration.payload(),
            "historically_validated": False,
            "exchangeability_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreCalibrationArtifactBuilder:
    """Construct calibration artifacts from held-out evidence."""

    def __init__(
        self,
        configuration: TyreUncertaintyConfig | None = None,
    ) -> None:
        self.configuration = configuration if configuration is not None else TyreUncertaintyConfig()

    def build(
        self,
        dataset: TyreCalibrationDataset,
        *,
        inference_artifact_fingerprint: str,
        model_fingerprint: str,
    ) -> TyreCalibrationArtifact:
        validate_digest(
            "model_fingerprint",
            model_fingerprint,
        )

        if dataset.model_fingerprint != model_fingerprint:
            raise TyreDegradationError("Calibration evidence belongs to another model.")

        calibration = TyreUncertaintyCalibrator(self.configuration).fit(dataset)

        return TyreCalibrationArtifact(
            inference_artifact_fingerprint=(inference_artifact_fingerprint),
            dataset=dataset,
            configuration=self.configuration,
            calibration=calibration,
        )
