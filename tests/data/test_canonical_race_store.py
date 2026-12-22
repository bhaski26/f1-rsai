import hashlib
import json
from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical_race import (
    CanonicalDriverEntry,
    CanonicalRaceLap,
    CanonicalSessionMetadata,
    RaceDataQuality,
    RaceIdentity,
    RaceSourceProvenance,
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_quality import (
    CanonicalRaceQualityValidator,
    QualitySeverity,
    is_clean_timed_lap,
)
from f1_rsai.data.canonical_race_store import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalRaceDatasetNotFound,
    CanonicalRaceStore,
    CanonicalRaceStoreError,
    canonical_multi_race_fingerprint,
    canonical_race_fingerprint,
    decode_canonical_race,
    encode_canonical_race,
)

TIMESTAMP = datetime(2026, 12, 22, 12, tzinfo=UTC)


def make_dataset(
    season=2024,
    round_number=4,
):
    session = SessionIdentity(
        race=RaceIdentity(
            season=season,
            round_number=round_number,
        )
    )

    def provenance(record_id):
        return RaceSourceProvenance(
            source="fastf1",
            source_record_id=(f"{session.session_key}:{record_id}"),
            retrieved_at=TIMESTAMP,
            provider_version="3.10.0",
            snapshot_manifest_sha256="a" * 64,
        )

    metadata = CanonicalSessionMetadata(
        session=session,
        provenance=provenance("metadata"),
        event_name="Test Grand Prix",
        session_name="Race",
    )

    driver = CanonicalDriverEntry(
        session=session,
        provenance=provenance("driver:1"),
        driver_id="max_verstappen",
        driver_number=1,
    )

    laps = tuple(
        CanonicalRaceLap(
            session=session,
            provenance=provenance(f"lap:1:{number}"),
            driver_id=driver.driver_id,
            driver_number=1,
            lap_number=number,
            lap_time_seconds=90,
            lap_start_seconds=(number - 1) * 90,
            lap_end_seconds=number * 90,
            compound=TyreCompound.MEDIUM,
            tyre_age_laps=number,
            position=1,
            is_accurate=True,
            is_deleted=False,
        )
        for number in range(1, 5)
    )

    return CanonicalRaceDataset(
        metadata=metadata,
        drivers=(driver,),
        laps=laps,
    )


@pytest.fixture
def dataset():
    return make_dataset()


@pytest.fixture
def validator():
    return CanonicalRaceQualityValidator()


@pytest.fixture
def store(tmp_path):
    return CanonicalRaceStore(tmp_path / "canonical")


def replace_lap(
    dataset,
    index,
    **changes,
):
    laps = list(dataset.laps)

    laps[index] = laps[index].model_copy(update=changes)

    return dataset.model_copy(update={"laps": tuple(laps)})


def issue_codes(report):
    return {issue.code for issue in report.issues}


def test_quality_report(
    dataset,
    validator,
):
    report = validator.validate(dataset)

    assert report.structurally_valid
    assert report.total_laps == 4
    assert report.valid_lap_times == 4
    assert report.missing_lap_times == 0
    assert report.consecutive_timed_pairs == 3
    assert report.clean_timed_pairs == 3
    assert report.lap_time_coverage == 1
    assert report.has_pace_candidates


def test_missing_optional_tables(
    dataset,
    validator,
):
    report = validator.validate(dataset)

    assert report.structurally_valid

    assert {
        "MISSING_WEATHER",
        "MISSING_RACE_CONTROL",
        "MISSING_RESULTS",
    }.issubset(issue_codes(report))


def test_empty_laps(
    dataset,
    validator,
):
    modified = dataset.model_copy(update={"laps": ()})

    report = validator.validate(modified)

    assert not report.structurally_valid
    assert not report.has_pace_candidates
    assert report.lap_time_coverage == 0
    assert "EMPTY_LAPS" in issue_codes(report)


def test_missing_lap_time(
    dataset,
    validator,
):
    modified = replace_lap(
        dataset,
        1,
        lap_time_seconds=None,
        quality_flag=RaceDataQuality.MISSING,
    )

    report = validator.validate(modified)

    assert report.missing_lap_times == 1
    assert report.lap_time_coverage == 0.75
    assert report.consecutive_timed_pairs == 1
    assert report.clean_timed_pairs == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"is_deleted": True},
        {"is_accurate": False},
        {"is_accurate": None},
        {"lap_time_seconds": None},
        {"pit_in_seconds": 80},
        {"pit_out_seconds": 10},
        {"quality_flag": RaceDataQuality.SUSPECT},
        {"quality_flag": RaceDataQuality.CONFLICTING},
    ],
)
def test_clean_lap_exclusions(
    dataset,
    changes,
):
    modified = dataset.laps[0].model_copy(update=changes)

    assert not is_clean_timed_lap(modified)


def test_internal_lap_gap(
    dataset,
    validator,
):
    modified = dataset.model_copy(
        update={
            "laps": (
                dataset.laps[0],
                dataset.laps[2],
                dataset.laps[3],
            )
        }
    )

    report = validator.validate(modified)

    assert report.internal_lap_gaps == 1
    assert report.clean_timed_pairs == 1
    assert "INTERNAL_LAP_GAPS" in issue_codes(report)


def test_unknown_driver(
    dataset,
    validator,
):
    modified = replace_lap(
        dataset,
        0,
        driver_id="unknown",
    )

    report = validator.validate(modified)

    assert not report.structurally_valid
    assert "UNKNOWN_DRIVER_LAPS" in issue_codes(report)


def test_nonmonotonic_completion(
    dataset,
    validator,
):
    modified = replace_lap(
        dataset,
        1,
        lap_start_seconds=0,
        lap_end_seconds=80,
    )

    report = validator.validate(modified)

    assert not report.structurally_valid

    assert "NONMONOTONIC_LAP_BOUNDARIES" in issue_codes(report)


def test_duplicate_provenance(
    dataset,
    validator,
):
    modified = replace_lap(
        dataset,
        1,
        provenance=dataset.laps[0].provenance,
    )

    report = validator.validate(modified)

    assert not report.structurally_valid
    assert "DUPLICATE_SOURCE_IDS" in issue_codes(report)


def test_missing_feature_coverage(
    dataset,
    validator,
):
    modified = replace_lap(
        dataset,
        0,
        compound=TyreCompound.UNKNOWN,
        tyre_age_laps=None,
        position=None,
        lap_start_seconds=None,
    )

    report = validator.validate(modified)

    assert report.unknown_compounds == 1
    assert report.missing_tyre_ages == 1
    assert report.missing_positions == 1
    assert report.missing_lap_boundaries == 1


def test_quality_validation_is_nonmutating(
    dataset,
    validator,
):
    original = dataset.model_dump_json()

    validator.validate(dataset)

    assert dataset.model_dump_json() == original


def test_quality_report_summary(
    dataset,
    validator,
):
    report = validator.validate(dataset)

    summary = report.summary()

    assert summary["structurally_valid"] is True
    assert summary["has_pace_candidates"] is True
    assert summary["error_count"] == 0

    assert report.warning_count == sum(
        issue.severity is QualitySeverity.WARNING for issue in report.issues
    )


def test_codec_round_trip(dataset):
    encoded = encode_canonical_race(dataset)

    restored = decode_canonical_race(encoded)

    assert restored == dataset


def test_deterministic_encoding(dataset):
    assert encode_canonical_race(dataset) == encode_canonical_race(dataset)


def test_fingerprint_matches_bytes(dataset):
    expected = hashlib.sha256(encode_canonical_race(dataset)).hexdigest()

    assert canonical_race_fingerprint(dataset) == expected


def test_fingerprint_changes_with_data(dataset):
    modified = replace_lap(
        dataset,
        0,
        lap_time_seconds=91,
    )

    assert canonical_race_fingerprint(modified) != canonical_race_fingerprint(dataset)


@pytest.mark.parametrize(
    "encoded",
    [
        b"",
        b"invalid",
        b"[]",
        b"null",
        b"{}",
        b'{"schema_version":1,"schema_version":1}',
        b'{"schema_version":NaN}',
        b'{"schema_version":Infinity}',
        b"\xff",
    ],
)
def test_invalid_encoding(encoded):
    with pytest.raises(CanonicalRaceStoreError):
        decode_canonical_race(encoded)


def test_noncanonical_encoding(dataset):
    payload = json.loads(encode_canonical_race(dataset))

    encoded = json.dumps(
        payload,
        indent=2,
    ).encode("utf-8")

    with pytest.raises(
        CanonicalRaceStoreError,
        match="not canonical",
    ):
        decode_canonical_race(encoded)


@pytest.mark.parametrize(
    "version",
    [0, CANONICAL_SCHEMA_VERSION + 1, True, "1", None],
)
def test_invalid_schema_version(
    dataset,
    version,
):
    payload = json.loads(encode_canonical_race(dataset))

    payload["schema_version"] = version

    with pytest.raises(
        CanonicalRaceStoreError,
        match="schema version",
    ):
        decode_canonical_race(json.dumps(payload).encode("utf-8"))


def test_save_and_load(
    store,
    dataset,
):
    path = store.save(dataset)

    fingerprint = canonical_race_fingerprint(dataset)

    assert path.name == f"{fingerprint}.json"
    assert path.is_file()
    assert store.load(fingerprint) == dataset


def test_reopen_store(
    store,
    dataset,
):
    store.save(dataset)

    reopened = CanonicalRaceStore(store.directory)

    assert reopened.load(canonical_race_fingerprint(dataset)) == dataset


def test_idempotent_save(
    store,
    dataset,
):
    first = store.save(dataset)
    original = first.read_bytes()
    original_mtime = first.stat().st_mtime_ns

    second = store.save(dataset)

    assert first == second
    assert second.read_bytes() == original
    assert second.stat().st_mtime_ns == original_mtime


def test_tampered_dataset_rejected(
    store,
    dataset,
):
    path = store.save(dataset)

    path.write_bytes(b"tampered")

    with pytest.raises(
        CanonicalRaceStoreError,
        match="fingerprint mismatch",
    ):
        store.load(path.stem)


def test_tampered_dataset_not_overwritten(
    store,
    dataset,
):
    path = store.save(dataset)

    path.write_bytes(b"tampered")

    with pytest.raises(CanonicalRaceStoreError):
        store.save(dataset)

    assert path.read_bytes() == b"tampered"


def test_missing_dataset(store):
    with pytest.raises(CanonicalRaceDatasetNotFound):
        store.load("a" * 64)


@pytest.mark.parametrize(
    "fingerprint",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "../outside",
        "G" * 64,
    ],
)
def test_invalid_fingerprint(
    store,
    fingerprint,
):
    with pytest.raises(
        CanonicalRaceStoreError,
        match="Invalid canonical dataset fingerprint",
    ):
        store.path_for(fingerprint)


def test_invalid_dataset_rejected(
    store,
    dataset,
):
    modified = dataset.model_copy(update={"laps": ()})

    with pytest.raises(
        CanonicalRaceStoreError,
        match="EMPTY_LAPS",
    ):
        store.save(modified)


def test_explicit_partial_storage(
    store,
    dataset,
):
    modified = dataset.model_copy(update={"laps": ()})

    path = store.save(
        modified,
        require_valid=False,
    )

    assert store.load(path.stem) == modified


def test_no_staging_files_after_save(
    store,
    dataset,
):
    store.save(dataset)

    assert list(store.directory.glob(".canonical-*.tmp")) == []


def test_multi_race_load(store):
    first = make_dataset(2023, 1)
    second = make_dataset(2024, 4)

    first_path = store.save(first)
    second_path = store.save(second)

    combined = store.load_many(
        (
            first_path.stem,
            second_path.stem,
        )
    )

    assert combined.race_count == 2
    assert combined.seasons == (2023, 2024)
    assert combined.total_laps == 8


def test_multi_race_fingerprint_order_independent():
    first = make_dataset(2023, 1)
    second = make_dataset(2024, 4)

    forward = CanonicalMultiRaceDataset(races=(first, second))

    reverse = CanonicalMultiRaceDataset(races=(second, first))

    assert canonical_multi_race_fingerprint(forward) == canonical_multi_race_fingerprint(reverse)


def test_empty_multi_race_load(store):
    with pytest.raises(CanonicalRaceStoreError):
        store.load_many(())


def test_duplicate_fingerprints(
    store,
    dataset,
):
    path = store.save(dataset)

    with pytest.raises(
        CanonicalRaceStoreError,
        match="Duplicate dataset fingerprints",
    ):
        store.load_many((path.stem, path.stem))


def test_duplicate_session_versions(
    store,
    dataset,
):
    modified = replace_lap(
        dataset,
        0,
        lap_time_seconds=91,
    )

    first = store.save(dataset)
    second = store.save(modified)

    with pytest.raises(
        CanonicalRaceStoreError,
        match="Invalid multi-race dataset",
    ):
        store.load_many((first.stem, second.stem))
