"""Regression tests for prediction-bound tyre calibration."""

from dataclasses import replace

import pytest
from tyre_calibration_fixtures import (
    make_inference_engine,
    make_request,
)

from f1_rsai.modeling.tyre_calibration_binding import (
    TyreBoundCalibrationBuilder,
    TyreCalibrationTarget,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)

TRAINING_RACES = tuple((2024, round_number) for round_number in range(1, 7))


@pytest.fixture(scope="module")
def inference():
    return make_inference_engine()


@pytest.fixture
def builder(inference):
    return TyreBoundCalibrationBuilder(inference)


def make_targets(inference, *, races=20):
    request = make_request()

    prediction = inference.predict(request).degradation_seconds

    return tuple(
        TyreCalibrationTarget(
            season=2025,
            round_number=round_number,
            stint_number=1,
            race_lap=race_lap,
            request=request,
            observed_degradation_seconds=prediction + 0.25,
        )
        for round_number in range(1, races + 1)
        for race_lap in range(10, 20)
    )


def test_predictions_generated_by_frozen_model(
    builder,
    inference,
):
    targets = make_targets(inference)

    dataset = builder.build_dataset(
        targets,
        training_races=TRAINING_RACES,
    )

    expected = inference.predict(targets[0].request).degradation_seconds

    assert dataset.observation_count == 200
    assert dataset.race_count == 20

    for observation in dataset.observations:
        assert observation.predicted_degradation_seconds == expected

        assert observation.absolute_residual_seconds == pytest.approx(0.25)


def test_calibration_artifact_binding(
    builder,
    inference,
):
    artifact = builder.build(
        make_targets(inference),
        training_races=TRAINING_RACES,
    )

    assert artifact.inference_artifact_fingerprint == inference.artifact.fingerprint()

    assert artifact.model_fingerprint == inference.artifact.model_fingerprint

    assert artifact.calibration.pooled.radius_seconds == pytest.approx(0.25)


def test_training_overlap_rejected(
    builder,
    inference,
):
    target = replace(
        make_targets(inference)[0],
        season=2024,
        round_number=1,
    )

    with pytest.raises(TyreDegradationError):
        builder.build_dataset(
            (target,),
            training_races=TRAINING_RACES,
        )


def test_earlier_calibration_rejected(
    builder,
    inference,
):
    target = replace(
        make_targets(inference)[0],
        season=2023,
    )

    with pytest.raises(TyreDegradationError):
        builder.build_dataset(
            (target,),
            training_races=TRAINING_RACES,
        )


def test_duplicate_calibration_target_rejected(
    builder,
    inference,
):
    target = make_targets(inference)[0]

    with pytest.raises(TyreDegradationError):
        builder.build_dataset(
            (target, target),
            training_races=TRAINING_RACES,
        )


def test_deterministic_target_order(
    builder,
    inference,
):
    targets = make_targets(inference)

    first = builder.build_dataset(
        targets,
        training_races=TRAINING_RACES,
    )

    second = builder.build_dataset(
        tuple(reversed(targets)),
        training_races=TRAINING_RACES,
    )

    assert first.fingerprint() == second.fingerprint()


def test_observation_change_changes_fingerprint(
    builder,
    inference,
):
    target = make_targets(inference)[0]

    first = builder.build_dataset(
        (target,),
        training_races=TRAINING_RACES,
    )

    second = builder.build_dataset(
        (
            replace(
                target,
                observed_degradation_seconds=(target.observed_degradation_seconds + 1.0),
            ),
        ),
        training_races=TRAINING_RACES,
    )

    assert first.fingerprint() != second.fingerprint()


@pytest.mark.parametrize(
    "changes",
    [
        {"season": 1900},
        {"round_number": 0},
        {"stint_number": 0},
        {"race_lap": 0},
        {"observed_degradation_seconds": float("nan")},
        {"observed_degradation_seconds": float("inf")},
    ],
)
def test_invalid_calibration_target(
    inference,
    changes,
):
    target = make_targets(inference)[0]

    with pytest.raises(TyreDegradationError):
        replace(target, **changes)
