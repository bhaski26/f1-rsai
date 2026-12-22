"""Shared deterministic calibration artifact fixtures."""

from test_tyre_hierarchical_model import (
    make_config,
    make_hierarchy_dataset,
    make_inventory,
)

from f1_rsai.modeling.tyre_calibrated_inference import (
    TyreCalibratedInferenceEngine,
)
from f1_rsai.modeling.tyre_calibration_artifact import (
    TyreCalibrationArtifactBuilder,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TyreHierarchyArtifactBuilder,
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

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


def make_inference_engine():
    dataset = make_hierarchy_dataset()

    fitted = TyreHierarchicalModel(make_config()).fit(
        dataset,
        make_inventory(dataset),
    )

    artifact = TyreHierarchyArtifactBuilder().build(fitted)

    return TyreHierarchyInferenceEngine(artifact)


def make_calibration_dataset(
    inference,
    *,
    races=20,
    radius=0.25,
):
    model_fingerprint = inference.artifact.model_fingerprint

    observations = tuple(
        TyreCalibrationObservation(
            season=2025,
            round_number=round_number,
            driver_id="D00",
            stint_number=1,
            race_lap=race_lap,
            compound=HARD,
            observed_degradation_seconds=1.0 + radius,
            predicted_degradation_seconds=1.0,
            model_fingerprint=model_fingerprint,
        )
        for round_number in range(1, races + 1)
        for race_lap in range(1, 11)
    )

    return TyreCalibrationDataset(
        model_fingerprint=model_fingerprint,
        source_dataset_fingerprint="b" * 64,
        training_races=tuple((2024, round_number) for round_number in range(1, 7)),
        observations=observations,
    )


def make_calibration_artifact(
    inference,
    *,
    races=20,
    radius=0.25,
    allow_pooled_fallback=True,
):
    dataset = make_calibration_dataset(
        inference,
        races=races,
        radius=radius,
    )

    configuration = TyreUncertaintyConfig(
        miscoverage=0.1,
        minimum_calibration_races=10,
        minimum_calibration_observations=100,
        allow_pooled_fallback=allow_pooled_fallback,
    )

    return TyreCalibrationArtifactBuilder(configuration).build(
        dataset,
        inference_artifact_fingerprint=(inference.artifact.fingerprint()),
        model_fingerprint=(inference.artifact.model_fingerprint),
    )


def make_calibrated_engine(
    inference,
    **kwargs,
):
    return TyreCalibratedInferenceEngine(
        inference,
        make_calibration_artifact(
            inference,
            **kwargs,
        ),
    )


def make_request(
    *,
    compound=HARD,
    age=15.0,
    reference=5.0,
    driver_id="D00",
    circuit_id="circuit_a",
):
    return TyreHierarchyInferenceRequest(
        compound=compound,
        driver_id=driver_id,
        circuit_id=circuit_id,
        tyre_age_laps=age,
        reference_age_laps=reference,
    )
