from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)

from f1_rsai.modeling.tyre_cliff_contract import (
    TyreCliffConfig,
    TyreCliffEvidenceStatus,
    TyreCliffPoint,
)
from f1_rsai.modeling.tyre_cliff_detection import (
    TyreCliffDetector,
    robust_degradation_rate,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    TyreDegradationRegime,
)


def make_points(
    *,
    historical_rate=0.05,
    recent_rate=0.05,
    count=11,
):
    return tuple(
        TyreCliffPoint(
            tyre_age_laps=index + 1,
            adjusted_pace_change_seconds=(
                historical_rate * min(index, 5) + recent_rate * max(0, index - 5)
            ),
        )
        for index in range(count)
    )


def make_piecewise(
    *,
    breakpoint=12.0,
    additional_rate=0.3,
    linear_rate=0.08,
):
    return TyreDegradationCurve(
        kind=TyreDegradationModelKind.PIECEWISE,
        linear_rate_seconds_per_lap=linear_rate,
        cliff_age_laps=breakpoint,
        cliff_rate_seconds_per_lap=additional_rate,
    )


def make_observations():
    dataset = make_mixed_dataset(
        compounds=(TyreDegradationCompound.HARD,),
        laps=22,
    )

    identity = dataset.observations[0].observation.identity

    return tuple(row for row in dataset.observations if row.observation.identity == identity)


@pytest.mark.parametrize(
    "rate",
    [0.0, 0.05, 0.3, -0.05],
)
def test_exact_robust_slope(rate):
    points = make_points(
        historical_rate=rate,
        recent_rate=rate,
    )

    assert robust_degradation_rate(points) == pytest.approx(rate)


def test_robust_slope_resists_outlier():
    points = list(make_points())

    points[5] = replace(
        points[5],
        adjusted_pace_change_seconds=100.0,
    )

    assert robust_degradation_rate(tuple(points)) == pytest.approx(0.05)


def test_insufficient_slope_points():
    with pytest.raises(TyreDegradationError):
        robust_degradation_rate(())


def test_duplicate_ages_rejected():
    points = (
        TyreCliffPoint(1, 0.0),
        TyreCliffPoint(1, 0.1),
    )

    with pytest.raises(TyreDegradationError):
        robust_degradation_rate(points)

    with pytest.raises(TyreDegradationError):
        TyreCliffDetector().detect(points)


def test_unordered_ages_rejected():
    with pytest.raises(TyreDegradationError):
        TyreCliffDetector().detect(tuple(reversed(make_points())))


def test_empty_history():
    result = TyreCliffDetector().detect(())

    assert result.assessment.regime == TyreDegradationRegime.UNKNOWN

    assert result.assessment.evidence_status == TyreCliffEvidenceStatus.INSUFFICIENT_HISTORY

    assert result.assessment.cutoff_age_laps is None
    assert not result.assessment.cliff_detected


def test_insufficient_history():
    result = TyreCliffDetector().detect(make_points(count=10))

    assert result.assessment.regime == TyreDegradationRegime.UNKNOWN

    assert result.assessment.observations_used == 10
    assert result.assessment.recent_rate is None


def test_discontinuous_history():
    points = make_points(count=12)

    result = TyreCliffDetector().detect(points[:5] + points[6:])

    assert result.assessment.evidence_status == TyreCliffEvidenceStatus.DISCONTINUOUS_HISTORY

    assert not result.assessment.cliff_detected


def test_stable_regime():
    result = TyreCliffDetector().detect(
        make_points(
            historical_rate=0.01,
            recent_rate=0.01,
        )
    )

    assert result.assessment.regime == TyreDegradationRegime.STABLE


def test_improving_pace_is_not_cliff():
    result = TyreCliffDetector().detect(
        make_points(
            historical_rate=-0.05,
            recent_rate=-0.05,
        )
    )

    assert result.assessment.regime == TyreDegradationRegime.STABLE

    assert not result.assessment.cliff_detected


def test_normal_degradation():
    result = TyreCliffDetector().detect(
        make_points(
            historical_rate=0.08,
            recent_rate=0.08,
        )
    )

    assert result.assessment.regime == TyreDegradationRegime.DEGRADING


def test_accelerated_degradation():
    result = TyreCliffDetector().detect(
        make_points(
            historical_rate=0.05,
            recent_rate=0.17,
        )
    )

    assert result.assessment.regime == TyreDegradationRegime.ACCELERATED

    assert not result.assessment.cliff_detected


def test_sustained_cliff_detected():
    result = TyreCliffDetector().detect(
        make_points(
            historical_rate=0.05,
            recent_rate=0.4,
        )
    )

    assessment = result.assessment

    assert assessment.cliff_detected

    assert assessment.regime == TyreDegradationRegime.CLIFF

    assert assessment.historical_rate == pytest.approx(0.05)

    assert assessment.recent_rate == pytest.approx(0.4)

    assert assessment.acceleration_rate == pytest.approx(0.35)

    assert assessment.persistent_intervals == 4


def test_high_constant_rate_is_not_cliff():
    result = TyreCliffDetector().detect(
        make_points(
            historical_rate=0.4,
            recent_rate=0.4,
        )
    )

    assert result.assessment.regime == TyreDegradationRegime.DEGRADING

    assert not result.assessment.cliff_detected


def test_isolated_latest_spike_is_not_cliff():
    points = list(make_points())

    points[-1] = replace(
        points[-1],
        adjusted_pace_change_seconds=20.0,
    )

    result = TyreCliffDetector().detect(tuple(points))

    assert not result.assessment.cliff_detected


def test_isolated_middle_spike_is_not_cliff():
    points = list(make_points())

    points[-3] = replace(
        points[-3],
        adjusted_pace_change_seconds=20.0,
    )

    result = TyreCliffDetector().detect(tuple(points))

    assert not result.assessment.cliff_detected


def test_interrupted_acceleration_not_cliff():
    points = list(
        make_points(
            historical_rate=0.05,
            recent_rate=0.4,
        )
    )

    points[-1] = replace(
        points[-1],
        adjusted_pace_change_seconds=(points[-2].adjusted_pace_change_seconds),
    )

    result = TyreCliffDetector().detect(tuple(points))

    assert not result.assessment.cliff_detected

    assert result.assessment.persistent_intervals == 0

    assert result.assessment.evidence_status == TyreCliffEvidenceStatus.INSUFFICIENT_PERSISTENCE


def test_history_window_is_bounded():
    result = TyreCliffDetector().detect(make_points(count=30))

    assert len(result.history) == 11
    assert result.history[0].tyre_age_laps == 20
    assert result.assessment.cutoff_age_laps == 30


def test_old_gap_outside_window_does_not_block():
    points = make_points(count=30)

    result = TyreCliffDetector().detect(points[:2] + points[3:])

    assert result.assessment.regime == TyreDegradationRegime.DEGRADING


def test_future_observations_do_not_leak():
    observations = make_observations()

    cutoff = observations[10].observation.completed_at_seconds

    detector = TyreCliffDetector()

    first = detector.detect_from_observations(
        observations[:11],
        cutoff_seconds=cutoff,
    )

    second = detector.detect_from_observations(
        observations,
        cutoff_seconds=cutoff,
    )

    assert first == second

    assert first.fingerprint() == second.fingerprint()


def test_future_pace_mutation_does_not_leak():
    observations = make_observations()

    cutoff = observations[10].observation.completed_at_seconds

    modified = observations[:11] + tuple(
        replace(
            row,
            observation=replace(
                row.observation,
                lap_time_seconds=(row.observation.lap_time_seconds + 50.0),
            ),
        )
        for row in observations[11:]
    )

    detector = TyreCliffDetector()

    assert detector.detect_from_observations(
        observations,
        cutoff_seconds=cutoff,
    ) == detector.detect_from_observations(
        modified,
        cutoff_seconds=cutoff,
    )


def test_cutoff_before_first_observation():
    result = TyreCliffDetector().detect_from_observations(
        make_observations(),
        cutoff_seconds=0.0,
    )

    assert result.history == ()
    assert not result.assessment.cliff_detected


def test_mixed_stints_rejected():
    dataset = make_mixed_dataset(
        compounds=(TyreDegradationCompound.HARD,),
    )

    with pytest.raises(
        TyreDegradationError,
        match="one stint",
    ):
        TyreCliffDetector().detect_from_observations(
            dataset.observations,
            cutoff_seconds=10000.0,
        )


def test_context_configuration_mismatch():
    observations = make_observations()

    modified = observations[:-1] + (
        replace(
            observations[-1],
            configuration_fingerprint="f" * 64,
        ),
    )

    with pytest.raises(
        TyreDegradationError,
        match="configuration mismatch",
    ):
        TyreCliffDetector().detect_from_observations(
            modified,
            cutoff_seconds=10000.0,
        )


def test_supported_piecewise_cliff():
    assessment = TyreCliffDetector().assess_piecewise_model(
        make_piecewise(),
        tuple(range(1, 25)),
        linear_rmse_seconds=1.0,
        piecewise_rmse_seconds=0.7,
    )

    assert assessment.cliff_supported

    assert assessment.observations_before_or_at == 12
    assert assessment.observations_after == 12

    assert assessment.rmse_improvement_fraction == pytest.approx(0.3)


def test_negligible_piecewise_acceleration():
    assessment = TyreCliffDetector().assess_piecewise_model(
        make_piecewise(
            additional_rate=1e-15,
        ),
        tuple(range(1, 25)),
        linear_rmse_seconds=1.0,
        piecewise_rmse_seconds=0.7,
    )

    assert not assessment.cliff_supported

    assert assessment.evidence_status == TyreCliffEvidenceStatus.INSUFFICIENT_ACCELERATION


def test_piecewise_insufficient_side_support():
    assessment = TyreCliffDetector().assess_piecewise_model(
        make_piecewise(breakpoint=3.0),
        tuple(range(1, 25)),
        linear_rmse_seconds=1.0,
        piecewise_rmse_seconds=0.7,
    )

    assert not assessment.cliff_supported

    assert assessment.evidence_status == TyreCliffEvidenceStatus.UNSUPPORTED_BREAKPOINT


@pytest.mark.parametrize(
    "piecewise_rmse",
    [0.99, 1.0, 1.1],
)
def test_insufficient_model_improvement(piecewise_rmse):
    assessment = TyreCliffDetector().assess_piecewise_model(
        make_piecewise(),
        tuple(range(1, 25)),
        linear_rmse_seconds=1.0,
        piecewise_rmse_seconds=piecewise_rmse,
    )

    assert not assessment.cliff_supported

    assert assessment.evidence_status == TyreCliffEvidenceStatus.INSUFFICIENT_MODEL_IMPROVEMENT


def test_zero_baseline_rmse():
    assessment = TyreCliffDetector().assess_piecewise_model(
        make_piecewise(),
        tuple(range(1, 25)),
        linear_rmse_seconds=0.0,
        piecewise_rmse_seconds=0.0,
    )

    assert assessment.rmse_improvement_fraction is None
    assert not assessment.cliff_supported


def test_non_piecewise_model_rejected():
    with pytest.raises(TyreDegradationError):
        TyreCliffDetector().assess_piecewise_model(
            TyreDegradationCurve(
                kind=TyreDegradationModelKind.LINEAR,
                linear_rate_seconds_per_lap=0.1,
            ),
            tuple(range(1, 25)),
            linear_rmse_seconds=1.0,
            piecewise_rmse_seconds=0.5,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"historical_window_laps": 2},
        {"recent_window_laps": 2},
        {"minimum_persistence_intervals": 5},
        {"minimum_persistence_intervals": 1},
        {"minimum_stable_rate": 0.0},
        {"minimum_acceleration_rate": -0.1},
        {"minimum_cliff_acceleration": 0.01},
        {"minimum_cliff_rate": 0.01},
        {"minimum_model_side_observations": 1},
        {"minimum_model_rmse_improvement_fraction": 0.0},
        {"minimum_model_rmse_improvement_fraction": 1.1},
        {"minimum_cliff_rate": float("nan")},
        {"minimum_cliff_rate": float("inf")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(TyreDegradationError):
        TyreCliffConfig(**kwargs)


@pytest.mark.parametrize(
    "age",
    [0, -1, True, 1.5],
)
def test_invalid_point_age(age):
    with pytest.raises(TyreDegradationError):
        TyreCliffPoint(age, 0.0)


@pytest.mark.parametrize(
    "pace",
    [float("nan"), float("inf"), -float("inf")],
)
def test_invalid_point_pace(pace):
    with pytest.raises(TyreDegradationError):
        TyreCliffPoint(1, pace)


def test_deterministic_result():
    detector = TyreCliffDetector()
    points = make_points()

    first = detector.detect(points)
    second = detector.detect(points)

    assert first == second

    assert first.fingerprint() == second.fingerprint()


def test_configuration_fingerprint():
    original = TyreCliffConfig()

    modified = replace(
        original,
        minimum_cliff_rate=0.3,
    )

    assert original.fingerprint() != modified.fingerprint()


def test_no_physical_failure_or_deployment_claim():
    result = TyreCliffDetector().detect(
        make_points(
            historical_rate=0.05,
            recent_rate=0.4,
        )
    )

    assert result.assessment.cliff_detected

    assert result.assessment.payload()["physical_tyre_failure_established"] is False

    assert result.payload()["historically_validated"] is False

    assert result.payload()["deployment_authorized"] is False
