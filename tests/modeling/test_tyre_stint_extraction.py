from dataclasses import replace
from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalRaceLap,
    CanonicalSessionMetadata,
    CanonicalTyreStint,
    RaceDataQuality,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    SessionType,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_stint_contract import (
    TyreLapExclusionReason,
    TyreStintExclusionReason,
    TyreStintExtractionConfig,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
    lap_exclusion_reason,
)


def make_dataset(
    *,
    season=2024,
    round_number=4,
    lap_count=10,
    initial_age=3,
    compound=TyreCompound.MEDIUM,
    session_type=SessionType.RACE,
):
    session = SessionIdentity(
        race=RaceIdentity(
            season=season,
            round_number=round_number,
        ),
        session_type=session_type,
    )

    provenance = RaceSourceProvenance(
        source="synthetic",
        source_record_id="synthetic-stint-fixture",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC),
        provider_version="1.0",
        snapshot_manifest_sha256="1" * 64,
    )

    metadata = CanonicalSessionMetadata(
        session=session,
        provenance=provenance,
        event_name="Synthetic Grand Prix",
        session_name="Race",
    )

    driver = CanonicalDriverEntry(
        session=session,
        provenance=provenance,
        driver_id="driver_a",
        driver_number=1,
    )

    laps = tuple(
        CanonicalRaceLap(
            session=session,
            provenance=provenance,
            driver_id="driver_a",
            driver_number=1,
            lap_number=number,
            lap_time_seconds=90.0 + number * 0.1,
            lap_start_seconds=(number - 1) * 100.0,
            lap_end_seconds=number * 100.0,
            stint_number=1,
            compound=compound,
            tyre_age_laps=initial_age + number - 1,
            track_status="1",
            is_accurate=True,
            is_deleted=False,
            quality_flag=RaceDataQuality.VALID,
        )
        for number in range(1, lap_count + 1)
    )

    stint = CanonicalTyreStint(
        session=session,
        provenance=provenance,
        quality_flag=RaceDataQuality.DERIVED,
        driver_id="driver_a",
        stint_number=1,
        compound=compound,
        first_lap=1,
        last_lap=lap_count,
        initial_tyre_age_laps=initial_age,
        final_tyre_age_laps=initial_age + lap_count - 1,
        fresh_tyre=False,
    )

    return CanonicalRaceDataset(
        metadata=metadata,
        drivers=(driver,),
        laps=laps,
        tyre_stints=(stint,),
    )


def replace_lap(dataset, index, **changes):
    laps = list(dataset.laps)

    laps[index] = laps[index].model_copy(update=changes)

    return dataset.model_copy(update={"laps": tuple(laps)})


def test_default_extraction():
    result = TyreStintExtractor().extract(make_dataset())

    assert result.source_lap_count == 10
    assert result.source_stint_count == 1
    assert result.stint_count == 1
    assert result.eligible_lap_count == 9
    assert len(result.excluded_laps) == 1

    assert result.excluded_laps[0].reason is TyreLapExclusionReason.OPENING_RACE_LAP


def test_used_tyre_age_preserved():
    result = TyreStintExtractor().extract(make_dataset(initial_age=7))

    stint = result.stints[0]

    assert stint.initial_tyre_age_laps == 7
    assert stint.reference_age_laps == 8
    assert stint.maximum_observed_age_laps == 16
    assert stint.fresh_tyre is False


def test_observation_preserves_canonical_provenance():
    dataset = make_dataset()
    result = TyreStintExtractor().extract(dataset)

    observation = result.stints[0].observations[0]

    assert observation.lap == dataset.laps[1]
    assert observation.lap.provenance == dataset.laps[1].provenance


def test_opening_lap_can_be_explicitly_included():
    config = TyreStintExtractionConfig(exclude_opening_race_lap=False)

    result = TyreStintExtractor(config).extract(make_dataset())

    assert result.eligible_lap_count == 10
    assert not result.excluded_laps


@pytest.mark.parametrize(
    "status",
    ["2", "4", "5", "6", "7", "12", "14", "16", "17"],
)
def test_non_green_track_excluded(status):
    dataset = replace_lap(
        make_dataset(),
        4,
        track_status=status,
    )

    result = TyreStintExtractor().extract(dataset)

    assert result.eligible_lap_count == 8

    assert any(
        exclusion.reason is TyreLapExclusionReason.NON_GREEN_TRACK
        for exclusion in result.excluded_laps
    )


@pytest.mark.parametrize(
    "status",
    [None, "", " "],
)
def test_unknown_track_status_excluded(status):
    lap = make_dataset().laps[2].model_copy(update={"track_status": status})

    assert (
        lap_exclusion_reason(
            lap,
            TyreStintExtractionConfig(),
        )
        is TyreLapExclusionReason.UNKNOWN_TRACK_STATUS
    )


def test_non_green_policy_can_be_relaxed():
    dataset = replace_lap(
        make_dataset(),
        4,
        track_status="4",
    )

    config = TyreStintExtractionConfig(require_green_track=False)

    result = TyreStintExtractor(config).extract(dataset)

    assert result.eligible_lap_count == 9


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {"lap_time_seconds": None},
            TyreLapExclusionReason.MISSING_LAP_TIME,
        ),
        (
            {"lap_end_seconds": None},
            TyreLapExclusionReason.MISSING_COMPLETION_TIME,
        ),
        (
            {"tyre_age_laps": None},
            TyreLapExclusionReason.MISSING_TYRE_AGE,
        ),
        (
            {"is_deleted": True},
            TyreLapExclusionReason.DELETED_LAP,
        ),
        (
            {"is_accurate": False},
            TyreLapExclusionReason.INACCURATE_LAP,
        ),
        (
            {"is_accurate": None},
            TyreLapExclusionReason.INACCURATE_LAP,
        ),
        (
            {"quality_flag": RaceDataQuality.SUSPECT},
            TyreLapExclusionReason.INVALID_QUALITY,
        ),
        (
            {"pit_in_seconds": 299.0},
            TyreLapExclusionReason.PIT_LAP,
        ),
        (
            {"pit_out_seconds": 201.0},
            TyreLapExclusionReason.PIT_LAP,
        ),
    ],
)
def test_individual_lap_eligibility(changes, reason):
    lap = make_dataset().laps[2].model_copy(update=changes)

    assert (
        lap_exclusion_reason(
            lap,
            TyreStintExtractionConfig(),
        )
        is reason
    )


def test_excluded_lap_does_not_reset_tyre_age():
    dataset = replace_lap(
        make_dataset(),
        4,
        track_status="4",
    )

    result = TyreStintExtractor().extract(dataset)

    observations = result.stints[0].observations

    assert [observation.tyre_age_laps for observation in observations] == [
        4,
        5,
        6,
        8,
        9,
        10,
        11,
        12,
    ]


def test_short_stint_excluded():
    result = TyreStintExtractor().extract(make_dataset(lap_count=5))

    assert result.stint_count == 0
    assert result.eligible_lap_count == 0
    assert len(result.excluded_laps) == 5
    assert len(result.excluded_stints) == 1

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.INSUFFICIENT_ELIGIBLE_LAPS

    assert result.excluded_stints[0].eligible_laps == 4


def test_minimum_eligible_lap_boundary():
    result = TyreStintExtractor().extract(make_dataset(lap_count=6))

    assert result.stint_count == 1
    assert result.eligible_lap_count == 5


@pytest.mark.parametrize(
    "compound",
    [
        TyreCompound.SOFT,
        TyreCompound.MEDIUM,
        TyreCompound.HARD,
    ],
)
def test_dry_compounds_retained(compound):
    result = TyreStintExtractor().extract(make_dataset(compound=compound))

    assert result.stint_count == 1


@pytest.mark.parametrize(
    "compound",
    [
        TyreCompound.INTERMEDIATE,
        TyreCompound.WET,
    ],
)
def test_wet_compounds_excluded_by_default(compound):
    result = TyreStintExtractor().extract(make_dataset(compound=compound))

    assert result.stint_count == 0

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.INELIGIBLE_COMPOUND


@pytest.mark.parametrize(
    "compound",
    [
        TyreCompound.INTERMEDIATE,
        TyreCompound.WET,
    ],
)
def test_wet_compounds_explicitly_enabled(compound):
    config = TyreStintExtractionConfig(include_wet_compounds=True)

    result = TyreStintExtractor(config).extract(make_dataset(compound=compound))

    assert result.stint_count == 1


def test_unknown_compound_always_excluded():
    config = TyreStintExtractionConfig(include_wet_compounds=True)

    result = TyreStintExtractor(config).extract(make_dataset(compound=TyreCompound.UNKNOWN))

    assert result.stint_count == 0


def test_missing_stint_record():
    dataset = make_dataset().model_copy(update={"tyre_stints": ()})

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0
    assert len(result.excluded_laps) == 10

    assert all(
        exclusion.reason is TyreLapExclusionReason.MISSING_STINT_RECORD
        for exclusion in result.excluded_laps
    )


def test_missing_stint_assignment():
    dataset = replace_lap(
        make_dataset(),
        4,
        stint_number=None,
    )

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0

    assert any(
        exclusion.reason is TyreLapExclusionReason.MISSING_STINT
        for exclusion in result.excluded_laps
    )


def test_missing_source_lap_rejects_stint():
    dataset = make_dataset()

    dataset = dataset.model_copy(update={"laps": dataset.laps[:4] + dataset.laps[5:]})

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.NONCONSECUTIVE_LAPS


def test_inconsistent_tyre_age_rejects_stint():
    dataset = replace_lap(
        make_dataset(),
        4,
        tyre_age_laps=30,
    )

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.INCONSISTENT_TYRE_AGE


def test_inconsistent_compound_rejects_stint():
    dataset = replace_lap(
        make_dataset(),
        4,
        compound=TyreCompound.HARD,
    )

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.INCONSISTENT_COMPOUND


def test_invalid_stint_boundary():
    dataset = make_dataset()

    stint = dataset.tyre_stints[0].model_copy(update={"last_lap": 11})

    dataset = dataset.model_copy(update={"tyre_stints": (stint,)})

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.INVALID_BOUNDARY


def test_inconsistent_initial_tyre_age():
    dataset = make_dataset()

    stint = dataset.tyre_stints[0].model_copy(update={"initial_tyre_age_laps": 1})

    dataset = dataset.model_copy(update={"tyre_stints": (stint,)})

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.INCONSISTENT_TYRE_AGE


def test_inconsistent_final_tyre_age():
    dataset = make_dataset()

    stint = dataset.tyre_stints[0].model_copy(update={"final_tyre_age_laps": 30})

    dataset = dataset.model_copy(update={"tyre_stints": (stint,)})

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0

    assert result.excluded_stints[0].reason is TyreStintExclusionReason.INCONSISTENT_TYRE_AGE


def test_nonchronological_completion_times():
    dataset = replace_lap(
        make_dataset(),
        4,
        lap_end_seconds=200.0,
    )

    result = TyreStintExtractor().extract(dataset)

    assert result.stint_count == 0


def test_duplicate_source_lap_rejected():
    dataset = make_dataset()

    dataset = dataset.model_copy(update={"laps": dataset.laps + (dataset.laps[0],)})

    with pytest.raises(
        TyreDegradationError,
        match="Duplicate canonical lap",
    ):
        TyreStintExtractor().extract(dataset)


def test_duplicate_source_stint_rejected():
    dataset = make_dataset()

    dataset = dataset.model_copy(update={"tyre_stints": dataset.tyre_stints + dataset.tyre_stints})

    with pytest.raises(
        TyreDegradationError,
        match="Duplicate canonical stint",
    ):
        TyreStintExtractor().extract(dataset)


def test_non_race_session_rejected():
    dataset = make_dataset(session_type=SessionType.QUALIFYING)

    with pytest.raises(
        TyreDegradationError,
        match="requires race sessions",
    ):
        TyreStintExtractor().extract(dataset)


def test_multi_race_extraction():
    collection = CanonicalMultiRaceDataset(
        races=(
            make_dataset(round_number=4),
            make_dataset(round_number=5),
        )
    )

    result = TyreStintExtractor().extract_multi_race(collection)

    assert result.race_count == 2
    assert result.stint_count == 2
    assert result.source_lap_count == 20
    assert result.eligible_lap_count == 18

    assert result.race_keys == (
        (2024, 4),
        (2024, 5),
    )


def test_deterministic_extraction():
    dataset = make_dataset()

    first = TyreStintExtractor().extract(dataset)
    second = TyreStintExtractor().extract(dataset)

    assert first == second
    assert first.fingerprint == second.fingerprint


def test_configuration_changes_fingerprint():
    dataset = make_dataset()

    first = TyreStintExtractor().extract(dataset)

    second = TyreStintExtractor(TyreStintExtractionConfig(minimum_eligible_laps=6)).extract(dataset)

    assert first.configuration_fingerprint != second.configuration_fingerprint

    assert first.fingerprint != second.fingerprint


def test_complete_inventory_accounting():
    result = TyreStintExtractor().extract(make_dataset())

    assert result.eligible_lap_count + len(result.excluded_laps) == result.source_lap_count

    assert result.stint_count + len(result.excluded_stints) == result.source_stint_count


def test_incomplete_lap_inventory_rejected():
    result = TyreStintExtractor().extract(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(result, source_lap_count=100)


def test_incomplete_stint_inventory_rejected():
    result = TyreStintExtractor().extract(make_dataset())

    with pytest.raises(TyreDegradationError):
        replace(result, source_stint_count=100)


def test_duplicate_exclusion_rejected():
    result = TyreStintExtractor().extract(make_dataset())

    with pytest.raises(
        TyreDegradationError,
        match="Duplicate lap identities",
    ):
        replace(
            result,
            source_lap_count=11,
            excluded_laps=(result.excluded_laps + result.excluded_laps),
        )


def test_summary():
    result = TyreStintExtractor().extract(make_dataset())

    summary = result.summary()

    assert summary["source_laps"] == 10
    assert summary["retained_stints"] == 1
    assert summary["eligible_laps"] == 9
    assert summary["coverage_fraction"] == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("minimum_eligible_laps", 0),
        ("minimum_eligible_laps", 1),
        ("minimum_eligible_laps", True),
        ("minimum_eligible_laps", 2.5),
        ("include_wet_compounds", 1),
        ("require_green_track", None),
        ("exclude_opening_race_lap", "yes"),
    ],
)
def test_invalid_extraction_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreStintExtractionConfig(**{field: value})
