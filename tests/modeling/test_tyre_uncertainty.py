from dataclasses import replace

import pytest

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_uncertainty_calibration import (
    TyreUncertaintyCalibrator,
    conformal_radius,
    degradation_interval,
    race_calibration_scores,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreCalibrationDataset,
    TyreCalibrationObservation,
    TyreUncertaintyConfig,
    TyreUncertaintyStatus,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT

MODEL_DIGEST = "a" * 64
SOURCE_DIGEST = "b" * 64


def make_configuration(**kwargs):
    values = {
        "miscoverage": 0.2,
        "minimum_calibration_races": 5,
        "minimum_calibration_observations": 10,
    }

    values.update(kwargs)

    return TyreUncertaintyConfig(**values)


def make_calibration_dataset(
    *,
    races=10,
    observations_per_race=10,
    compound=HARD,
    radius=None,
):
    rows = tuple(
        TyreCalibrationObservation(
            season=2024,
            round_number=round_number,
            driver_id="D1",
            stint_number=1,
            race_lap=lap,
            compound=compound,
            observed_degradation_seconds=(1.0 + (round_number / 10 if radius is None else radius)),
            predicted_degradation_seconds=1.0,
            model_fingerprint=MODEL_DIGEST,
        )
        for round_number in range(1, races + 1)
        for lap in range(
            1,
            observations_per_race + 1,
        )
    )

    return TyreCalibrationDataset(
        model_fingerprint=MODEL_DIGEST,
        source_dataset_fingerprint=SOURCE_DIGEST,
        training_races=((2023, 22),),
        observations=rows,
    )


@pytest.fixture
def calibration():
    return TyreUncertaintyCalibrator(make_configuration()).fit(make_calibration_dataset())


def test_race_score_inventory():
    dataset = make_calibration_dataset()

    scores = race_calibration_scores(dataset.observations)

    assert len(scores) == 10

    assert sum(score.observation_count for score in scores) == 100

    assert scores[-1].maximum_absolute_residual_seconds == 1.0


def test_race_maximum_residual():
    dataset = make_calibration_dataset(
        races=1,
        observations_per_race=3,
    )

    rows = dataset.observations[:-1] + (
        replace(
            dataset.observations[-1],
            observed_degradation_seconds=5.0,
        ),
    )

    scores = race_calibration_scores(rows)

    assert len(scores) == 1

    assert scores[0].maximum_absolute_residual_seconds == 4.0


def test_negative_observed_pace_is_supported():
    dataset = make_calibration_dataset()

    row = replace(
        dataset.observations[0],
        observed_degradation_seconds=-1.0,
    )

    assert row.absolute_residual_seconds == 2.0


def test_exact_conformal_rank():
    configuration = make_configuration()

    assert configuration.conformal_rank(10) == 9


def test_exact_conformal_radius(calibration):
    assert calibration.pooled.radius_seconds == pytest.approx(0.9)

    assert calibration.pooled.conformal_rank == 9


def test_compound_specific_calibration(calibration):
    result = calibration.estimate_for(HARD)

    assert result.status == TyreUncertaintyStatus.CALIBRATED

    assert result.local_race_count == 10
    assert result.effective_race_count == 10
    assert result.local_observation_count == 100


@pytest.mark.parametrize(
    "compound",
    [MEDIUM, SOFT],
)
def test_pooled_fallback(calibration, compound):
    result = calibration.estimate_for(compound)

    assert result.status == TyreUncertaintyStatus.POOLED_FALLBACK

    assert result.local_race_count == 0
    assert result.effective_race_count == 10

    assert result.radius_seconds == calibration.pooled.radius_seconds


def test_pooled_fallback_disabled():
    result = TyreUncertaintyCalibrator(
        make_configuration(
            allow_pooled_fallback=False,
        )
    ).fit(make_calibration_dataset())

    assert result.estimate_for(SOFT).status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE

    assert result.estimate_for(SOFT).radius_seconds is None


def test_insufficient_races():
    result = TyreUncertaintyCalibrator().fit(
        make_calibration_dataset(
            races=1,
            observations_per_race=200,
        )
    )

    assert result.pooled.radius_seconds is None

    assert result.pooled.status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE


def test_insufficient_observations():
    result = TyreUncertaintyCalibrator().fit(
        make_calibration_dataset(
            races=10,
            observations_per_race=1,
        )
    )

    assert result.pooled.radius_seconds is None


def test_finite_sample_rank_unavailable():
    configuration = make_configuration(
        miscoverage=0.01,
    )

    dataset = make_calibration_dataset()

    scores = race_calibration_scores(dataset.observations)

    assert configuration.conformal_rank(10) > 10

    assert (
        conformal_radius(
            scores,
            configuration,
        )
        is None
    )


def test_empty_calibration_dataset():
    dataset = make_calibration_dataset(
        races=0,
    )

    result = TyreUncertaintyCalibrator().fit(dataset)

    assert result.pooled.radius_seconds is None
    assert result.pooled.local_race_count == 0


def test_zero_residual_radius_supported():
    dataset = make_calibration_dataset(
        radius=0.0,
    )

    result = TyreUncertaintyCalibrator(make_configuration()).fit(dataset)

    assert result.pooled.radius_seconds == 0.0

    assert result.pooled.status == TyreUncertaintyStatus.CALIBRATED


def test_training_calibration_overlap_rejected():
    dataset = make_calibration_dataset()

    with pytest.raises(
        TyreDegradationError,
        match="overlap",
    ):
        replace(
            dataset,
            training_races=((2024, 1),),
        )


def test_calibration_before_training_rejected():
    dataset = make_calibration_dataset()

    with pytest.raises(
        TyreDegradationError,
        match="follow training",
    ):
        replace(
            dataset,
            training_races=((2025, 1),),
        )


def test_missing_training_provenance_rejected():
    dataset = make_calibration_dataset()

    with pytest.raises(TyreDegradationError):
        replace(
            dataset,
            training_races=(),
        )


def test_duplicate_calibration_rows_rejected():
    dataset = make_calibration_dataset()

    with pytest.raises(TyreDegradationError):
        replace(
            dataset,
            observations=(
                dataset.observations[0],
                *dataset.observations,
            ),
        )


def test_unordered_calibration_rows_rejected():
    dataset = make_calibration_dataset()

    with pytest.raises(TyreDegradationError):
        replace(
            dataset,
            observations=tuple(reversed(dataset.observations)),
        )


def test_calibration_model_mismatch():
    dataset = make_calibration_dataset()

    with pytest.raises(
        TyreDegradationError,
        match="fingerprint mismatch",
    ):
        replace(
            dataset,
            model_fingerprint="c" * 64,
        )


def test_prediction_interval(calibration):
    interval = degradation_interval(
        calibration,
        HARD,
        prediction_seconds=2.0,
        model_fingerprint=MODEL_DIGEST,
    )

    assert interval.lower_seconds == pytest.approx(1.1)
    assert interval.upper_seconds == pytest.approx(2.9)
    assert interval.nominal_coverage == pytest.approx(0.8)


def test_signed_interval_lower_bound(calibration):
    interval = degradation_interval(
        calibration,
        HARD,
        prediction_seconds=0.2,
        model_fingerprint=MODEL_DIGEST,
    )

    assert interval.lower_seconds == pytest.approx(-0.7)


def test_interval_model_mismatch(calibration):
    with pytest.raises(
        TyreDegradationError,
        match="does not match",
    ):
        degradation_interval(
            calibration,
            HARD,
            prediction_seconds=1.0,
            model_fingerprint="c" * 64,
        )


def test_unavailable_interval():
    calibration = TyreUncertaintyCalibrator().fit(make_calibration_dataset(races=1))

    interval = degradation_interval(
        calibration,
        HARD,
        prediction_seconds=1.0,
        model_fingerprint=MODEL_DIGEST,
    )

    assert interval.lower_seconds is None
    assert interval.upper_seconds is None
    assert interval.radius_seconds is None


def test_deterministic_calibration():
    dataset = make_calibration_dataset()

    calibrator = TyreUncertaintyCalibrator(make_configuration())

    first = calibrator.fit(dataset)
    second = calibrator.fit(dataset)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_calibration_provenance(calibration):
    assert calibration.model_fingerprint == MODEL_DIGEST

    assert calibration.calibration_dataset_fingerprint == make_calibration_dataset().fingerprint()


def test_higher_coverage_cannot_reduce_radius():
    dataset = make_calibration_dataset(
        races=20,
    )

    lower = TyreUncertaintyCalibrator(
        make_configuration(
            miscoverage=0.2,
        )
    ).fit(dataset)

    higher = TyreUncertaintyCalibrator(
        make_configuration(
            miscoverage=0.1,
        )
    ).fit(dataset)

    assert lower.pooled.radius_seconds is not None
    assert higher.pooled.radius_seconds is not None

    assert higher.pooled.radius_seconds >= lower.pooled.radius_seconds


@pytest.mark.parametrize(
    "kwargs",
    [
        {"miscoverage": 0.0},
        {"miscoverage": 1.0},
        {"miscoverage": -0.1},
        {"miscoverage": float("nan")},
        {"miscoverage": float("inf")},
        {"minimum_calibration_races": 1},
        {"minimum_calibration_races": True},
        {"minimum_calibration_observations": 1},
        {"allow_pooled_fallback": 1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(TyreDegradationError):
        TyreUncertaintyConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"season": 1949},
        {"round_number": 0},
        {"driver_id": ""},
        {"driver_id": " D1 "},
        {"stint_number": 0},
        {"race_lap": 0},
        {"compound": TyreDegradationCompound.WET},
        {"predicted_degradation_seconds": -1.0},
        {"observed_degradation_seconds": float("nan")},
        {"predicted_degradation_seconds": float("inf")},
        {"model_fingerprint": "invalid"},
    ],
)
def test_invalid_calibration_observation(kwargs):
    row = make_calibration_dataset().observations[0]

    with pytest.raises(TyreDegradationError):
        replace(row, **kwargs)


def test_no_unsupported_validation_claim(calibration):
    payload = calibration.payload()

    assert payload["exchangeability_verified"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False
