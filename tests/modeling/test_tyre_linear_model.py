from dataclasses import replace

import pytest

from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_context_contract import (
    TyreContextConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreStintIdentity,
)
from f1_rsai.modeling.tyre_degradation_math import (
    relative_degradation,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TyreFeatureDataset,
    TyrePaceObservation,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearExclusionReason,
    TyreLinearFitConfig,
    TyreLinearFitMethod,
)
from f1_rsai.modeling.tyre_linear_model import (
    TyreLinearModel,
    huber_weight,
    weighted_linear_rate,
)


def make_dataset(
    *,
    rate=0.08,
    races=3,
    stints_per_race=2,
    laps=10,
    outlier=None,
    reference_offset=0.0,
    initial_age=4,
):
    observations = []

    for race in range(1, races + 1):
        for stint in range(1, stints_per_race + 1):
            identity = TyreStintIdentity(
                season=2024,
                round_number=race,
                driver_id=f"driver_{stint}",
                stint_number=1,
            )

            reference_time = 96.0 + reference_offset

            for age in range(laps):
                lap_time = reference_time if age == 0 else 96.0 + rate * age

                if outlier is not None and race == 1 and stint == 1 and age == laps - 1:
                    lap_time += outlier

                observations.append(
                    TyrePaceObservation(
                        identity=identity,
                        compound=TyreDegradationCompound.MEDIUM,
                        reference_race_lap=10,
                        race_lap=10 + age,
                        reference_age_laps=initial_age,
                        tyre_age_laps=initial_age + age,
                        reference_lap_time_seconds=reference_time,
                        lap_time_seconds=lap_time,
                        reference_completed_at_seconds=1000.0,
                        completed_at_seconds=(1000.0 + age * 100.0),
                    )
                )

    features = TyreFeatureDataset(
        source_dataset_fingerprint="1" * 64,
        extraction_fingerprint="2" * 64,
        configuration_fingerprint="3" * 64,
        observations=tuple(observations),
        feature_rows=(),
        training_rows=(),
    )

    return TyreContextAdjuster(TyreContextConfig(enable_fuel_adjustment=False)).adjust(features)


def test_default_configuration():
    config = TyreLinearFitConfig()

    assert config.method is TyreLinearFitMethod.HUBER
    assert config.minimum_training_races == 3
    assert config.race_balanced_weights
    assert config.stint_balanced_weights


@pytest.mark.parametrize(
    "method",
    list(TyreLinearFitMethod),
)
@pytest.mark.parametrize(
    "rate",
    [0.0, 0.025, 0.08, 0.2, 0.5],
)
def test_exact_synthetic_recovery(method, rate):
    result = TyreLinearModel(TyreLinearFitConfig(method=method)).fit(make_dataset(rate=rate))

    assert result.rate_seconds_per_lap == pytest.approx(
        rate,
        abs=1e-10,
    )

    assert result.summary.weighted_rmse_seconds < 1e-10
    assert result.summary.converged


def test_negative_rate_constrained_to_zero():
    result = TyreLinearModel().fit(make_dataset(rate=-0.1))

    assert result.rate_seconds_per_lap == 0.0
    assert result.summary.lower_bound_active


def test_upper_rate_bound():
    config = TyreLinearFitConfig(maximum_rate_seconds_per_lap=0.1)

    result = TyreLinearModel(config).fit(make_dataset(rate=0.5))

    assert result.rate_seconds_per_lap == 0.1
    assert result.summary.upper_bound_active


def test_absolute_age_reference():
    result = TyreLinearModel().fit(make_dataset(initial_age=12))

    assert result.summary.minimum_observed_age_laps == 12
    assert result.summary.maximum_observed_age_laps == 21

    assert relative_degradation(
        result.curve,
        20.0,
        reference_age_laps=12.0,
    ) == pytest.approx(0.64)


def test_reference_observations_excluded():
    result = TyreLinearModel().fit(make_dataset())

    assert result.summary.source_observations == 60
    assert result.summary.training_observations == 54
    assert result.summary.excluded_observations == 6

    assert all(
        row.reason is TyreLinearExclusionReason.REFERENCE_OBSERVATION
        for row in result.summary.excluded
    )


def test_extreme_observation_excluded():
    result = TyreLinearModel().fit(make_dataset(outlier=50.0))

    assert result.summary.training_observations == 53

    assert (
        sum(
            row.reason is TyreLinearExclusionReason.EXTREME_PACE_CHANGE
            for row in result.summary.excluded
        )
        == 1
    )

    assert result.rate_seconds_per_lap == pytest.approx(0.08)


def test_abnormal_reference_rejected():
    with pytest.raises(
        TyreDegradationError,
        match="Insufficient training races",
    ):
        TyreLinearModel().fit(make_dataset(reference_offset=60.0))


def test_huber_reduces_outlier_influence():
    dataset = make_dataset(outlier=8.0)

    ordinary = TyreLinearModel(TyreLinearFitConfig(method=TyreLinearFitMethod.LEAST_SQUARES)).fit(
        dataset
    )

    robust = TyreLinearModel().fit(dataset)

    assert abs(robust.rate_seconds_per_lap - 0.08) < abs(ordinary.rate_seconds_per_lap - 0.08)


def test_insufficient_races():
    with pytest.raises(
        TyreDegradationError,
        match="Insufficient training races",
    ):
        TyreLinearModel().fit(make_dataset(races=1))


def test_insufficient_stints():
    with pytest.raises(
        TyreDegradationError,
        match="Insufficient training stints",
    ):
        TyreLinearModel().fit(make_dataset(stints_per_race=1))


def test_insufficient_observations():
    config = TyreLinearFitConfig(minimum_training_observations=100)

    with pytest.raises(
        TyreDegradationError,
        match="Insufficient training observations",
    ):
        TyreLinearModel(config).fit(make_dataset())


def test_insufficient_per_stint_observations():
    config = TyreLinearFitConfig(minimum_observations_per_stint=20)

    with pytest.raises(TyreDegradationError):
        TyreLinearModel(config).fit(make_dataset())


@pytest.mark.parametrize(
    "residual, expected",
    [
        (0.0, 1.0),
        (0.5, 1.0),
        (1.0, 1.0),
        (2.0, 0.5),
        (-2.0, 0.5),
        (10.0, 0.1),
    ],
)
def test_huber_weight(residual, expected):
    assert huber_weight(
        residual,
        1.0,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "delta",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_huber_delta(delta):
    with pytest.raises(TyreDegradationError):
        huber_weight(1.0, delta)


def test_weighted_rate():
    result = weighted_linear_rate(
        (1.0, 2.0, 3.0),
        (0.1, 0.2, 0.3),
        (1.0, 2.0, 3.0),
        maximum_rate=2.0,
    )

    assert result == pytest.approx(0.1)


def test_weighted_rate_zero_age_rejected():
    with pytest.raises(TyreDegradationError):
        weighted_linear_rate(
            (0.0,),
            (1.0,),
            (1.0,),
            maximum_rate=2.0,
        )


def test_weighted_rate_mismatched_inventory():
    with pytest.raises(TyreDegradationError):
        weighted_linear_rate(
            (1.0, 2.0),
            (0.1,),
            (1.0,),
            maximum_rate=2.0,
        )


def test_negative_weight_rejected():
    with pytest.raises(TyreDegradationError):
        weighted_linear_rate(
            (1.0,),
            (0.1,),
            (-1.0,),
            maximum_rate=2.0,
        )


def test_zero_weights_rejected():
    with pytest.raises(TyreDegradationError):
        weighted_linear_rate(
            (1.0,),
            (0.1,),
            (0.0,),
            maximum_rate=2.0,
        )


def test_race_balanced_weights():
    dataset = make_dataset()

    rows = tuple(
        row
        for row in dataset.observations
        if row.observation.age_since_reference > 0
        and (row.observation.identity.round_number != 1 or row.observation.age_since_reference <= 3)
    )

    weights = TyreLinearModel().base_weights(rows)

    for race in (1, 2, 3):
        total = sum(
            weight
            for row, weight in zip(
                rows,
                weights,
                strict=True,
            )
            if row.observation.identity.round_number == race
        )

        assert total == pytest.approx(1.0 / 3.0)


def test_stint_balanced_weights():
    dataset = make_dataset()

    rows = tuple(
        row
        for row in dataset.observations
        if row.observation.age_since_reference > 0
        and (
            row.observation.identity.driver_id != "driver_1"
            or row.observation.age_since_reference <= 3
        )
    )

    model = TyreLinearModel(TyreLinearFitConfig(race_balanced_weights=False))

    weights = model.base_weights(rows)

    stint_keys = {row.observation.identity.stint_key for row in rows}

    for key in stint_keys:
        total = sum(
            weight
            for row, weight in zip(
                rows,
                weights,
                strict=True,
            )
            if row.observation.identity.stint_key == key
        )

        assert total == pytest.approx(1.0 / 6.0)


def test_unbalanced_weights():
    dataset = make_dataset()

    model = TyreLinearModel(
        TyreLinearFitConfig(
            race_balanced_weights=False,
            stint_balanced_weights=False,
        )
    )

    weights = model.base_weights(dataset.observations)

    assert all(weight == pytest.approx(1.0 / 60.0) for weight in weights)


def test_nonconvergence_rejected():
    config = TyreLinearFitConfig(
        maximum_iterations=1,
        convergence_tolerance=1e-15,
    )

    with pytest.raises(
        TyreDegradationError,
        match="did not converge",
    ):
        TyreLinearModel(config).fit(make_dataset(outlier=8.0))


def test_zero_baseline_comparison():
    result = TyreLinearModel().fit(make_dataset())

    assert result.summary.zero_baseline_rmse_seconds > 0

    assert result.summary.rmse_improvement_fraction == pytest.approx(1.0)


def test_zero_baseline_improvement_undefined():
    result = TyreLinearModel().fit(make_dataset(rate=0.0))

    assert result.summary.rmse_improvement_fraction is None


def test_deterministic_fit():
    dataset = make_dataset(outlier=8.0)

    first = TyreLinearModel().fit(dataset)
    second = TyreLinearModel().fit(dataset)

    assert first == second
    assert first.fingerprint == second.fingerprint


def test_input_dataset_unchanged():
    dataset = make_dataset(outlier=50.0)

    original_fingerprint = dataset.fingerprint

    TyreLinearModel().fit(dataset)

    assert dataset.fingerprint == original_fingerprint
    assert dataset.observation_count == 60


def test_provenance_preserved():
    dataset = make_dataset()

    model = TyreLinearModel()
    result = model.fit(dataset)

    assert result.summary.source_dataset_fingerprint == dataset.source_dataset_fingerprint

    assert result.summary.adjusted_dataset_fingerprint == dataset.fingerprint

    assert result.summary.configuration_fingerprint == model.config.fingerprint


def test_configuration_fingerprint_changes():
    first = TyreLinearFitConfig()

    second = replace(
        first,
        huber_delta_seconds=0.5,
    )

    assert first.fingerprint != second.fingerprint


@pytest.mark.parametrize(
    "field",
    [
        "minimum_training_races",
        "minimum_training_stints",
        "minimum_training_observations",
        "minimum_observations_per_stint",
        "maximum_iterations",
    ],
)
@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5],
)
def test_invalid_integer_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreLinearFitConfig(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "maximum_absolute_pace_change_seconds",
        "maximum_reference_deviation_seconds",
        "maximum_rate_seconds_per_lap",
        "huber_delta_seconds",
        "convergence_tolerance",
    ],
)
@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_numeric_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreLinearFitConfig(**{field: value})


def test_invalid_method():
    with pytest.raises(TyreDegradationError):
        TyreLinearFitConfig(method="unknown")


def test_invalid_boolean():
    with pytest.raises(TyreDegradationError):
        TyreLinearFitConfig(race_balanced_weights=1)


def test_invalid_summary_inventory():
    result = TyreLinearModel().fit(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result.summary,
            training_observations=1,
        )


def test_result_configuration_mismatch():
    result = TyreLinearModel().fit(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            configuration=TyreLinearFitConfig(huber_delta_seconds=0.5),
        )


def test_training_metrics_not_validation_metrics():
    result = TyreLinearModel().fit(make_dataset())

    assert result.summary.payload()["metrics_scope"] == "training_only"


def test_deployment_not_authorized():
    result = TyreLinearModel().fit(make_dataset())

    assert result.payload()["deployment_authorized"] is False
    assert result.payload()["historically_validated"] is False
