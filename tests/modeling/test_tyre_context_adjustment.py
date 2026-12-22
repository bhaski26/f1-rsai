from dataclasses import replace

import pytest

from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
    calculate_fuel_change,
    calculate_track_change,
    restore_observed_pace_change,
)
from f1_rsai.modeling.tyre_context_contract import (
    TyreContextComponents,
    TyreContextConfig,
    TyreContextEvidence,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreStintIdentity,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TyreFeatureDataset,
    TyrePaceObservation,
)


def make_observation(
    elapsed=20,
    observed_change=-0.4,
):
    return TyrePaceObservation(
        identity=TyreStintIdentity(
            season=2024,
            round_number=4,
            driver_id="driver_a",
            stint_number=1,
        ),
        compound=TyreDegradationCompound.MEDIUM,
        reference_race_lap=10,
        race_lap=10 + elapsed,
        reference_age_laps=4,
        tyre_age_laps=4 + elapsed,
        reference_lap_time_seconds=96.0,
        lap_time_seconds=96.0 + observed_change,
        reference_completed_at_seconds=1000.0,
        completed_at_seconds=1000.0 + elapsed * 100.0,
    )


def make_dataset():
    return TyreFeatureDataset(
        source_dataset_fingerprint="1" * 64,
        extraction_fingerprint="2" * 64,
        configuration_fingerprint="3" * 64,
        observations=(
            make_observation(0, 0.0),
            make_observation(1, -0.1),
            make_observation(2, -0.2),
            make_observation(5, 0.2),
            make_observation(20, -0.4),
        ),
        feature_rows=(),
        training_rows=(),
    )


def test_default_configuration():
    config = TyreContextConfig()

    assert config.fuel_burn_kg_per_lap == 1.8
    assert config.fuel_sensitivity_seconds_per_kg == 0.035
    assert config.enable_fuel_adjustment
    assert not config.enable_track_adjustment


def test_default_fuel_effect():
    assert TyreContextConfig().fuel_effect_seconds_per_lap == pytest.approx(0.063)


@pytest.mark.parametrize(
    "laps, expected",
    [
        (0, 0.0),
        (1, -0.063),
        (5, -0.315),
        (10, -0.63),
        (20, -1.26),
        (50, -3.15),
    ],
)
def test_fuel_formula(laps, expected):
    assert calculate_fuel_change(
        laps,
        TyreContextConfig(),
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "laps",
    [-1, True, 1.5, None],
)
def test_invalid_elapsed_laps(laps):
    with pytest.raises(TyreDegradationError):
        calculate_fuel_change(
            laps,
            TyreContextConfig(),
        )


@pytest.mark.parametrize(
    "field",
    [
        "fuel_burn_kg_per_lap",
        "fuel_sensitivity_seconds_per_kg",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf"), True],
)
def test_invalid_fuel_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreContextConfig(**{field: value})


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("inf"), float("nan")],
)
def test_invalid_adjustment_limit(value):
    with pytest.raises(TyreDegradationError):
        TyreContextConfig(maximum_absolute_adjustment_seconds=value)


@pytest.mark.parametrize(
    "field",
    [
        "enable_fuel_adjustment",
        "enable_track_adjustment",
    ],
)
@pytest.mark.parametrize(
    "value",
    [0, 1, "true", None],
)
def test_invalid_boolean_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreContextConfig(**{field: value})


def test_fuel_adjustment_disabled():
    config = TyreContextConfig(enable_fuel_adjustment=False)

    assert calculate_fuel_change(20, config) == 0.0


def test_zero_fuel_consumption():
    config = TyreContextConfig(fuel_burn_kg_per_lap=0.0)

    assert calculate_fuel_change(20, config) == 0.0


def test_zero_fuel_sensitivity():
    config = TyreContextConfig(fuel_sensitivity_seconds_per_kg=0.0)

    assert calculate_fuel_change(20, config) == 0.0


def test_track_adjustment_disabled():
    config = TyreContextConfig(track_evolution_seconds_per_lap=-0.02)

    assert calculate_track_change(20, config) == 0.0


@pytest.mark.parametrize(
    "rate, expected",
    [
        (-0.02, -0.4),
        (0.02, 0.4),
        (0.0, 0.0),
    ],
)
def test_track_adjustment_formula(rate, expected):
    config = TyreContextConfig(
        enable_track_adjustment=True,
        track_evolution_seconds_per_lap=rate,
    )

    assert calculate_track_change(
        20,
        config,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -float("inf"), True],
)
def test_invalid_track_rate(value):
    with pytest.raises(TyreDegradationError):
        TyreContextConfig(track_evolution_seconds_per_lap=value)


def test_reference_adjustment_is_zero():
    row = TyreContextAdjuster().adjust_observation(make_observation(0, 0.0))

    assert row.adjusted_pace_change_seconds == 0.0
    assert row.context.total_context_change_seconds == 0.0


def test_fuel_masks_degradation():
    row = TyreContextAdjuster().adjust_observation(make_observation())

    assert row.observed_pace_change_seconds == pytest.approx(-0.4)

    assert row.context.fuel_change_seconds == pytest.approx(-1.26)

    assert row.adjusted_pace_change_seconds == pytest.approx(0.86)


def test_negative_adjusted_change_preserved():
    row = TyreContextAdjuster().adjust_observation(make_observation(20, -2.0))

    assert row.adjusted_pace_change_seconds == pytest.approx(-0.74)


def test_positive_observed_change():
    row = TyreContextAdjuster().adjust_observation(make_observation(20, 1.0))

    assert row.adjusted_pace_change_seconds == pytest.approx(2.26)


def test_combined_fuel_and_track_adjustment():
    config = TyreContextConfig(
        enable_track_adjustment=True,
        track_evolution_seconds_per_lap=-0.02,
    )

    row = TyreContextAdjuster(config).adjust_observation(make_observation())

    assert row.context.total_context_change_seconds == pytest.approx(-1.66)

    assert row.adjusted_pace_change_seconds == pytest.approx(1.26)


def test_no_adjustment_preserves_observation():
    config = TyreContextConfig(
        enable_fuel_adjustment=False,
        enable_track_adjustment=False,
    )

    row = TyreContextAdjuster(config).adjust_observation(make_observation())

    assert row.adjusted_pace_change_seconds == row.observed_pace_change_seconds


def test_missing_weather_and_traffic_explicit():
    row = TyreContextAdjuster().adjust_observation(make_observation())

    assert row.context.weather_change_seconds is None
    assert row.context.traffic_change_seconds is None
    assert not row.context.complete_context


def test_default_evidence_labels():
    components = TyreContextAdjuster().components(20)

    assert components.fuel_evidence is TyreContextEvidence.ASSUMED

    assert components.track_evidence is TyreContextEvidence.UNAVAILABLE


def test_disabled_fuel_evidence():
    config = TyreContextConfig(enable_fuel_adjustment=False)

    components = TyreContextAdjuster(config).components(20)

    assert components.fuel_evidence is TyreContextEvidence.UNAVAILABLE


def test_excessive_adjustment_rejected():
    config = TyreContextConfig(maximum_absolute_adjustment_seconds=0.5)

    with pytest.raises(
        TyreDegradationError,
        match="exceeds configured limit",
    ):
        TyreContextAdjuster(config).components(20)


def test_combined_adjustment_limit():
    config = TyreContextConfig(
        enable_track_adjustment=True,
        track_evolution_seconds_per_lap=-0.05,
        maximum_absolute_adjustment_seconds=2.0,
    )

    with pytest.raises(TyreDegradationError):
        TyreContextAdjuster(config).components(20)


def test_component_limit_even_if_effects_cancel():
    config = TyreContextConfig(
        enable_track_adjustment=True,
        track_evolution_seconds_per_lap=0.063,
        maximum_absolute_adjustment_seconds=1.0,
    )

    with pytest.raises(TyreDegradationError):
        TyreContextAdjuster(config).components(20)


def test_unavailable_nonzero_fuel_rejected():
    with pytest.raises(TyreDegradationError):
        TyreContextComponents(
            fuel_change_seconds=-1.0,
            track_change_seconds=0.0,
            fuel_evidence=TyreContextEvidence.UNAVAILABLE,
            track_evidence=TyreContextEvidence.UNAVAILABLE,
        )


def test_unavailable_nonzero_track_rejected():
    with pytest.raises(TyreDegradationError):
        TyreContextComponents(
            fuel_change_seconds=0.0,
            track_change_seconds=1.0,
            fuel_evidence=TyreContextEvidence.UNAVAILABLE,
            track_evidence=TyreContextEvidence.UNAVAILABLE,
        )


@pytest.mark.parametrize(
    "field",
    [
        "weather_change_seconds",
        "traffic_change_seconds",
    ],
)
def test_uncalibrated_context_rejected(field):
    components = TyreContextAdjuster().components(20)

    with pytest.raises(TyreDegradationError):
        replace(
            components,
            **{field: 0.1},
        )


def test_reference_nonzero_context_rejected():
    row = TyreContextAdjuster().adjust_observation(make_observation(0, 0.0))

    with pytest.raises(TyreDegradationError):
        replace(
            row,
            context=TyreContextAdjuster().components(10),
        )


@pytest.mark.parametrize(
    "observed_change",
    [-3.0, -0.4, 0.0, 1.0, 5.0],
)
def test_adjustment_round_trip(observed_change):
    row = TyreContextAdjuster().adjust_observation(make_observation(20, observed_change))

    restored = restore_observed_pace_change(
        row.adjusted_pace_change_seconds,
        row.context,
    )

    assert restored == pytest.approx(row.observed_pace_change_seconds)


def test_dataset_inventory():
    result = TyreContextAdjuster().adjust(make_dataset())

    assert result.observation_count == 5
    assert result.stint_count == 1
    assert result.race_count == 1


def test_dataset_provenance():
    dataset = make_dataset()
    adjuster = TyreContextAdjuster()

    result = adjuster.adjust(dataset)

    assert result.source_dataset_fingerprint == dataset.source_dataset_fingerprint

    assert result.extraction_fingerprint == dataset.extraction_fingerprint

    assert result.feature_dataset_fingerprint == dataset.fingerprint

    assert result.configuration_fingerprint == adjuster.config.fingerprint


def test_original_observations_preserved():
    dataset = make_dataset()

    result = TyreContextAdjuster().adjust(dataset)

    assert tuple(row.observation for row in result.observations) == dataset.observations


def test_deterministic_adjustment():
    dataset = make_dataset()

    first = TyreContextAdjuster().adjust(dataset)
    second = TyreContextAdjuster().adjust(dataset)

    assert first == second
    assert first.fingerprint == second.fingerprint


def test_configuration_changes_fingerprint():
    dataset = make_dataset()

    first = TyreContextAdjuster().adjust(dataset)

    second = TyreContextAdjuster(TyreContextConfig(fuel_burn_kg_per_lap=1.5)).adjust(dataset)

    assert first.fingerprint != second.fingerprint


def test_duplicate_adjusted_observation_rejected():
    result = TyreContextAdjuster().adjust(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            observations=(result.observations + result.observations[:1]),
        )


def test_missing_reference_rejected():
    result = TyreContextAdjuster().adjust(make_dataset())

    with pytest.raises(
        TyreDegradationError,
        match="no reference observation",
    ):
        replace(
            result,
            observations=result.observations[1:],
        )


def test_unordered_adjusted_observations_rejected():
    result = TyreContextAdjuster().adjust(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            observations=tuple(reversed(result.observations)),
        )


def test_configuration_mismatch_rejected():
    result = TyreContextAdjuster().adjust(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            configuration_fingerprint="4" * 64,
        )


def test_future_observations_do_not_change_adjustment():
    dataset = make_dataset()

    changed = replace(
        dataset,
        observations=(dataset.observations[:-1] + (make_observation(20, 5.0),)),
    )

    adjuster = TyreContextAdjuster()

    first = adjuster.adjust(dataset)
    second = adjuster.adjust(changed)

    assert first.observations[:-1] == second.observations[:-1]


def test_absolute_age_not_used_as_elapsed_fuel_burn():
    observation = make_observation(20, -0.4)

    older_tyre = replace(
        observation,
        reference_age_laps=10,
        tyre_age_laps=30,
    )

    adjuster = TyreContextAdjuster()

    assert (
        adjuster.adjust_observation(observation).context
        == adjuster.adjust_observation(older_tyre).context
    )


def test_excluded_lap_gaps_preserve_elapsed_distance():
    row = TyreContextAdjuster().adjust_observation(make_observation(5, 0.2))

    assert row.context.fuel_change_seconds == pytest.approx(-0.315)


def test_deployment_not_authorized():
    result = TyreContextAdjuster().adjust(make_dataset())

    assert result.payload()["deployment_authorized"] is False


def test_summary_inventory():
    result = TyreContextAdjuster().adjust(make_dataset())

    summary = result.summary()

    assert summary["observations"] == 5
    assert summary["stints"] == 1
    assert summary["races"] == 1
    assert summary["empirically_calibrated"] is False
    assert summary["weather_adjusted"] is False
    assert summary["traffic_adjusted"] is False
