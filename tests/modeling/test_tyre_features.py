from dataclasses import replace
from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical_race import (
    CanonicalRaceLap,
    RaceDataQuality,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreStintIdentity,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TYRE_FEATURE_NAMES,
    TyreFeatureConfig,
)
from f1_rsai.modeling.tyre_stint_contract import (
    ExtractedTyreStint,
    TyreLapExclusion,
    TyreLapExclusionReason,
    TyreStintDataset,
    TyreStintExtractionConfig,
    TyreStintObservation,
)


def make_observations(
    *,
    lap_numbers=(2, 3, 4, 5, 6, 7),
    times=(96.0, 95.8, 96.1, 96.4, 96.2, 96.5),
    compound=TyreCompound.MEDIUM,
    initial_age=4,
    round_number=4,
):
    identity = TyreStintIdentity(
        season=2024,
        round_number=round_number,
        driver_id="driver_a",
        stint_number=1,
    )

    session = SessionIdentity(
        race=RaceIdentity(
            season=2024,
            round_number=round_number,
        )
    )

    provenance = RaceSourceProvenance(
        source="synthetic",
        source_record_id="tyre-feature-fixture",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC),
        snapshot_manifest_sha256="1" * 64,
    )

    return tuple(
        TyreStintObservation(
            identity=identity,
            lap=CanonicalRaceLap(
                session=session,
                provenance=provenance,
                quality_flag=RaceDataQuality.VALID,
                driver_id="driver_a",
                driver_number=1,
                lap_number=number,
                lap_time_seconds=time,
                lap_start_seconds=(number - 1) * 100.0,
                lap_end_seconds=number * 100.0,
                position=3,
                stint_number=1,
                compound=compound,
                tyre_age_laps=initial_age + number - 2,
                track_status="1",
                is_accurate=True,
                is_deleted=False,
            ),
        )
        for number, time in zip(
            lap_numbers,
            times,
            strict=True,
        )
    )


def make_dataset(
    observations=None,
    *,
    eligibility=None,
):
    if observations is None:
        observations = make_observations()

    if eligibility is None:
        eligibility = TyreStintExtractionConfig()

    first = observations[0]
    last = observations[-1]

    stint = ExtractedTyreStint(
        identity=first.identity,
        compound=first.compound,
        first_lap=first.lap_number,
        last_lap=last.lap_number,
        initial_tyre_age_laps=first.tyre_age_laps,
        final_tyre_age_laps=last.tyre_age_laps,
        fresh_tyre=False,
        observations=observations,
    )

    retained_laps = {observation.lap_number for observation in observations}

    excluded = tuple(
        TyreLapExclusion(
            season=first.identity.season,
            round_number=first.identity.round_number,
            driver_id=first.identity.driver_id,
            lap_number=number,
            stint_number=first.identity.stint_number,
            reason=TyreLapExclusionReason.NON_GREEN_TRACK,
        )
        for number in range(
            first.lap_number,
            last.lap_number + 1,
        )
        if number not in retained_laps
    )

    return TyreStintDataset(
        source_dataset_fingerprint="2" * 64,
        configuration_fingerprint=eligibility.fingerprint,
        source_lap_count=len(observations) + len(excluded),
        source_stint_count=1,
        stints=(stint,),
        excluded_laps=excluded,
        excluded_stints=(),
    )


def test_default_feature_inventory():
    result = TyreFeatureBuilder().build(make_dataset())

    assert result.observation_count == 6
    assert result.feature_count == 6
    assert result.training_count == 5
    assert result.stint_count == 1
    assert result.race_count == 1


def test_reference_observation_zero_change():
    result = TyreFeatureBuilder().build(make_dataset())

    reference = result.observations[0]

    assert reference.age_since_reference == 0
    assert reference.observed_pace_change_seconds == 0.0


def test_negative_observed_pace_change_preserved():
    result = TyreFeatureBuilder().build(make_dataset())

    assert result.observations[1].observed_pace_change_seconds == pytest.approx(-0.2)


def test_positive_observed_pace_change_preserved():
    result = TyreFeatureBuilder().build(make_dataset())

    assert result.observations[-1].observed_pace_change_seconds == pytest.approx(0.5)


def test_absolute_used_tyre_age_preserved():
    observations = make_observations(initial_age=8)

    result = TyreFeatureBuilder().build(make_dataset(observations))

    assert result.observations[0].tyre_age_laps == 8
    assert result.observations[-1].tyre_age_laps == 13

    features = result.feature_rows[0].features

    assert features.reference_tyre_age_laps == 8
    assert features.current_tyre_age_laps == 8
    assert features.target_tyre_age_laps == 9


def test_first_feature_has_no_previous_lap():
    row = TyreFeatureBuilder().build_from_history(make_observations()[:1])

    assert row.features.previous_lap_time_seconds is None
    assert row.features.rolling_mean_3_seconds == 96.0
    assert row.features.rolling_mean_5_seconds == 96.0
    assert row.features.rolling_std_5_seconds == 0.0


def test_previous_lap_time():
    row = TyreFeatureBuilder().build_from_history(make_observations()[:3])

    assert row.features.previous_lap_time_seconds == 95.8


def test_rolling_mean_3():
    row = TyreFeatureBuilder().build_from_history(make_observations())

    assert row.features.rolling_mean_3_seconds == pytest.approx((96.4 + 96.2 + 96.5) / 3)


def test_rolling_mean_5():
    row = TyreFeatureBuilder().build_from_history(make_observations())

    assert row.features.rolling_mean_5_seconds == pytest.approx(
        (95.8 + 96.1 + 96.4 + 96.2 + 96.5) / 5
    )


def test_rolling_standard_deviation():
    row = TyreFeatureBuilder().build_from_history(make_observations())

    assert row.features.rolling_std_5_seconds > 0


def test_feature_schema_order():
    row = TyreFeatureBuilder().build_from_history(make_observations())

    assert tuple(row.features.predictors()) == TYRE_FEATURE_NAMES
    assert len(TYRE_FEATURE_NAMES) == 22


@pytest.mark.parametrize(
    "compound",
    [
        TyreCompound.SOFT,
        TyreCompound.MEDIUM,
        TyreCompound.HARD,
    ],
)
def test_dry_compound_encoding(compound):
    row = TyreFeatureBuilder().build_from_history(make_observations(compound=compound))

    predictors = row.features.predictors()

    encoded = {name: value for name, value in predictors.items() if name.startswith("compound_")}

    assert sum(encoded.values()) == 1
    assert encoded[f"compound_{compound.value}"] == 1


@pytest.mark.parametrize(
    "compound",
    [
        TyreCompound.INTERMEDIATE,
        TyreCompound.WET,
    ],
)
def test_wet_compound_encoding(compound):
    eligibility = TyreStintExtractionConfig(include_wet_compounds=True)

    row = TyreFeatureBuilder(eligibility=eligibility).build_from_history(
        make_observations(compound=compound)
    )

    assert row.features.predictors()[f"compound_{compound.value}"] == 1


def test_wet_history_rejected_by_default():
    with pytest.raises(TyreDegradationError):
        TyreFeatureBuilder().build_from_history(make_observations(compound=TyreCompound.WET))


def test_minimum_history_configuration():
    result = TyreFeatureBuilder(TyreFeatureConfig(minimum_history_laps=3)).build(make_dataset())

    assert result.observation_count == 6
    assert result.feature_count == 4
    assert result.training_count == 3


def test_insufficient_history_rejected():
    builder = TyreFeatureBuilder(TyreFeatureConfig(minimum_history_laps=3))

    with pytest.raises(
        TyreDegradationError,
        match="Insufficient feature history",
    ):
        builder.build_from_history(make_observations()[:2])


def test_empty_history_rejected():
    with pytest.raises(
        TyreDegradationError,
        match="cannot be empty",
    ):
        TyreFeatureBuilder().build_from_history(())


def test_gap_resets_consecutive_history():
    observations = make_observations(lap_numbers=(2, 3, 5, 6, 7, 8))

    row = TyreFeatureBuilder().build_from_history(observations[:3])

    assert row.features.observed_history_laps == 3
    assert row.features.consecutive_history_laps == 1
    assert row.features.previous_lap_time_seconds is None
    assert row.features.rolling_mean_3_seconds == 96.1
    assert row.features.rolling_std_5_seconds == 0.0


def test_gap_preserves_original_reference():
    observations = make_observations(lap_numbers=(2, 3, 5, 6, 7, 8))

    row = TyreFeatureBuilder().build_from_history(observations[:3])

    assert row.reference_race_lap == 2
    assert row.features.reference_tyre_age_laps == 4
    assert row.features.current_tyre_age_laps == 7
    assert row.features.reference_lap_time_seconds == 96.0


def test_no_training_pair_across_gap():
    observations = make_observations(lap_numbers=(2, 3, 5, 6, 7, 8))

    result = TyreFeatureBuilder().build(make_dataset(observations))

    assert result.observation_count == 6
    assert result.training_count == 4

    assert all(row.feature_row.features.current_race_lap != 3 for row in result.training_rows)


def test_terminal_observation_has_feature_without_target():
    result = TyreFeatureBuilder().build(make_dataset())

    terminal = result.feature_rows[-1]

    assert terminal.features.current_race_lap == 7
    assert terminal.features.target_race_lap == 8

    assert terminal.row_key not in {row.feature_row.row_key for row in result.training_rows}


def test_training_target_signed_pace_change():
    result = TyreFeatureBuilder().build(make_dataset())

    target = result.training_rows[0]

    assert target.target_lap_time_seconds == 95.8
    assert target.target_pace_change_seconds == pytest.approx(-0.2)
    assert target.next_lap_delta_seconds == pytest.approx(-0.2)


def test_target_completion_follows_prediction():
    result = TyreFeatureBuilder().build(make_dataset())

    assert all(
        row.target_completed_at_seconds > row.feature_row.prediction_at_seconds
        for row in result.training_rows
    )


def test_target_completion_leakage_rejected():
    result = TyreFeatureBuilder().build(make_dataset())

    row = result.training_rows[0]

    with pytest.raises(TyreDegradationError):
        replace(
            row,
            target_completed_at_seconds=(row.feature_row.prediction_at_seconds),
        )


def test_prefix_features_match_batch_features():
    observations = make_observations()

    builder = TyreFeatureBuilder()

    result = builder.build(make_dataset(observations))

    for index, row in enumerate(result.feature_rows):
        assert row == builder.build_from_history(observations[: index + 1])


def test_future_target_mutation_does_not_change_features():
    original = make_observations()

    changed = make_observations(times=(96.0, 95.8, 96.1, 110.0, 111.0, 112.0))

    builder = TyreFeatureBuilder()

    first = builder.build(make_dataset(original))
    second = builder.build(make_dataset(changed))

    assert first.feature_rows[:3] == second.feature_rows[:3]

    assert (
        first.training_rows[2].target_lap_time_seconds
        != second.training_rows[2].target_lap_time_seconds
    )


def test_future_stint_length_not_a_predictor():
    row = TyreFeatureBuilder().build_from_history(make_observations()[:3])

    predictors = row.features.predictors()

    forbidden = {
        "last_lap",
        "final_tyre_age_laps",
        "final_stint_length",
        "remaining_stint_laps",
        "target_lap_time_seconds",
        "target_completed_at_seconds",
    }

    assert forbidden.isdisjoint(predictors)


def test_duplicate_history_rejected():
    observations = make_observations()

    with pytest.raises(TyreDegradationError):
        TyreFeatureBuilder().build_from_history(observations[:2] + (observations[1],))


def test_reversed_history_rejected():
    with pytest.raises(TyreDegradationError):
        TyreFeatureBuilder().build_from_history(tuple(reversed(make_observations())))


def test_mixed_race_history_rejected():
    first = make_observations(round_number=4)
    second = make_observations(round_number=5)

    with pytest.raises(
        TyreDegradationError,
        match="multiple stint identities",
    ):
        TyreFeatureBuilder().build_from_history(first[:1] + second[1:2])


def test_mixed_compound_history_rejected():
    first = make_observations(compound=TyreCompound.MEDIUM)
    second = make_observations(compound=TyreCompound.HARD)

    with pytest.raises(
        TyreDegradationError,
        match="multiple compounds",
    ):
        TyreFeatureBuilder().build_from_history(first[:1] + second[1:2])


def test_non_green_history_rejected():
    observations = make_observations()

    invalid = replace(
        observations[1],
        lap=observations[1].lap.model_copy(update={"track_status": "4"}),
    )

    with pytest.raises(
        TyreDegradationError,
        match="Ineligible history observation",
    ):
        TyreFeatureBuilder().build_from_history(observations[:1] + (invalid,))


def test_eligibility_configuration_mismatch():
    dataset = make_dataset()

    builder = TyreFeatureBuilder(eligibility=TyreStintExtractionConfig(include_wet_compounds=True))

    with pytest.raises(
        TyreDegradationError,
        match="configurations differ",
    ):
        builder.build(dataset)


def test_deterministic_feature_dataset():
    dataset = make_dataset()

    first = TyreFeatureBuilder().build(dataset)
    second = TyreFeatureBuilder().build(dataset)

    assert first == second
    assert first.fingerprint == second.fingerprint


def test_feature_configuration_changes_fingerprint():
    dataset = make_dataset()

    first = TyreFeatureBuilder().build(dataset)

    second = TyreFeatureBuilder(TyreFeatureConfig(minimum_history_laps=2)).build(dataset)

    assert first.configuration_fingerprint != second.configuration_fingerprint

    assert first.fingerprint != second.fingerprint


def test_source_provenance_preserved():
    dataset = make_dataset()

    result = TyreFeatureBuilder().build(dataset)

    assert result.source_dataset_fingerprint == dataset.source_dataset_fingerprint

    assert result.extraction_fingerprint == dataset.fingerprint


def test_duplicate_feature_rows_rejected():
    result = TyreFeatureBuilder().build(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            feature_rows=(result.feature_rows + result.feature_rows[:1]),
        )


def test_duplicate_pace_observations_rejected():
    result = TyreFeatureBuilder().build(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            observations=(result.observations + result.observations[:1]),
        )


def test_duplicate_training_rows_rejected():
    result = TyreFeatureBuilder().build(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            training_rows=(result.training_rows + result.training_rows[:1]),
        )


def test_missing_source_observation_rejected():
    result = TyreFeatureBuilder().build(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(
            result,
            observations=result.observations[1:],
        )


def test_modified_target_rejected():
    result = TyreFeatureBuilder().build(make_dataset())

    modified = replace(
        result.training_rows[0],
        target_lap_time_seconds=120.0,
    )

    with pytest.raises(
        TyreDegradationError,
        match="does not match source observation",
    ):
        replace(
            result,
            training_rows=((modified,) + result.training_rows[1:]),
        )


def test_invalid_target_age_rejected():
    row = TyreFeatureBuilder().build_from_history(make_observations())

    with pytest.raises(TyreDegradationError):
        replace(
            row.features,
            target_tyre_age_laps=100,
        )


def test_unknown_feature_compound_rejected():
    row = TyreFeatureBuilder().build_from_history(make_observations())

    with pytest.raises(TyreDegradationError):
        replace(
            row.features,
            compound=TyreDegradationCompound.UNKNOWN,
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5, None],
)
def test_invalid_minimum_history(value):
    with pytest.raises(TyreDegradationError):
        TyreFeatureConfig(minimum_history_laps=value)


def test_summary_inventory():
    result = TyreFeatureBuilder().build(make_dataset())

    summary = result.summary()

    assert summary["observations"] == 6
    assert summary["feature_rows"] == 6
    assert summary["training_rows"] == 5
    assert summary["predictors"] == 22
    assert summary["negative_pace_changes"] == 1
    assert summary["positive_pace_changes"] == 4
    assert summary["zero_pace_changes"] == 1
