from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.data.persistence.parquet import (
    CanonicalDatasetError,
    read_canonical_laps,
    write_canonical_laps,
)
from f1_rsai.data.validation.canonical_quality import (
    CanonicalLapQualityAnalyzer,
)
from f1_rsai.features.readiness import (
    ModelingReadinessAnalyzer,
    ModelingReadinessConfig,
)
from f1_rsai.features.temporal import RacePaceFeatureGenerator


def _make_record(
    *,
    lap_number: int,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    season: int = 2024,
    race_round: int = 4,
    driver_id: str = "driver_a",
    quality_flag: QualityFlag = QualityFlag.VALID,
) -> CanonicalLapRecord:
    """Create a deterministic canonical observation."""

    return CanonicalLapRecord(
        season=season,
        round=race_round,
        driver_id=driver_id,
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source="jolpica",
        source_record_id=(f"{season}:{race_round}:{driver_id}:{lap_number}"),
        retrieved_at=datetime(
            2026,
            9,
            22,
            11,
            31,
            21,
            123456,
            tzinfo=timezone(timedelta(hours=5, minutes=30)),
        ),
        quality_flag=quality_flag,
    )


@pytest.fixture
def integration_records() -> list[CanonicalLapRecord]:
    """Provide mixed canonical observations for integration tests."""

    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=94.0,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=96.0,
        ),
        _make_record(
            lap_number=3,
            lap_time_seconds=None,
            quality_flag=QualityFlag.MISSING,
        ),
        _make_record(
            lap_number=4,
            lap_time_seconds=98.0,
            position=None,
        ),
        _make_record(
            lap_number=5,
            lap_time_seconds=97.0,
        ),
        _make_record(
            lap_number=7,
            lap_time_seconds=99.0,
        ),
        _make_record(
            lap_number=8,
            lap_time_seconds=93.0,
            quality_flag=QualityFlag.DERIVED,
        ),
        _make_record(
            lap_number=9,
            lap_time_seconds=96.0,
        ),
        _make_record(
            lap_number=10,
            lap_time_seconds=1714.647,
        ),
        _make_record(
            lap_number=11,
            lap_time_seconds=95.0,
        ),
    ]

    records.extend(
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=100.0 - lap_number,
            driver_id="driver_b",
        )
        for lap_number in range(1, 6)
    )

    records.extend(
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=110.0 - lap_number,
            race_round=5,
        )
        for lap_number in range(1, 5)
    )

    records.extend(
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=120.0 - lap_number,
            season=2025,
        )
        for lap_number in range(1, 5)
    )

    return records


@pytest.fixture
def persisted_dataset(
    tmp_path: Path,
    integration_records: list[CanonicalLapRecord],
) -> Path:
    """Persist observations in an isolated temporary directory."""

    destination = tmp_path / "canonical_dataset"

    write_canonical_laps(
        integration_records,
        destination,
        source_acquisition="integration_test",
    )

    return destination


def test_canonical_round_trip(
    integration_records: list[CanonicalLapRecord],
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    assert len(loaded) == len(integration_records) == 23
    assert loaded == integration_records


@pytest.mark.parametrize(
    "accepted_flags",
    [
        (QualityFlag.VALID,),
        (QualityFlag.VALID, QualityFlag.DERIVED),
        (QualityFlag.DERIVED,),
        tuple(QualityFlag),
    ],
)
def test_inference_preserved_after_persistence(
    integration_records: list[CanonicalLapRecord],
    persisted_dataset: Path,
    accepted_flags: tuple[QualityFlag, ...],
) -> None:
    config = ModelingReadinessConfig(
        accepted_quality_flags=accepted_flags,
    )

    generator = RacePaceFeatureGenerator(config)

    expected = generator.generate_features(integration_records)

    loaded = read_canonical_laps(persisted_dataset)

    actual = generator.generate_features(loaded)

    assert actual == expected


@pytest.mark.parametrize(
    "accepted_flags",
    [
        (QualityFlag.VALID,),
        (QualityFlag.VALID, QualityFlag.DERIVED),
        (QualityFlag.DERIVED,),
        tuple(QualityFlag),
    ],
)
def test_training_preserved_after_persistence(
    integration_records: list[CanonicalLapRecord],
    persisted_dataset: Path,
    accepted_flags: tuple[QualityFlag, ...],
) -> None:
    config = ModelingReadinessConfig(
        accepted_quality_flags=accepted_flags,
    )

    generator = RacePaceFeatureGenerator(config)

    expected = generator.generate_training_records(integration_records)

    loaded = read_canonical_laps(persisted_dataset)

    actual = generator.generate_training_records(loaded)

    assert actual == expected


def test_quality_report_preserved_after_persistence(
    integration_records: list[CanonicalLapRecord],
    persisted_dataset: Path,
) -> None:
    analyzer = CanonicalLapQualityAnalyzer()

    expected = analyzer.analyze(integration_records)

    loaded = read_canonical_laps(persisted_dataset)

    actual = analyzer.analyze(loaded)

    assert actual == expected
    assert actual.overview.total_records == 23


@pytest.mark.parametrize(
    "accepted_flags",
    [
        (QualityFlag.VALID,),
        (QualityFlag.VALID, QualityFlag.DERIVED),
        (QualityFlag.DERIVED,),
        tuple(QualityFlag),
    ],
)
def test_readiness_preserved_after_persistence(
    integration_records: list[CanonicalLapRecord],
    persisted_dataset: Path,
    accepted_flags: tuple[QualityFlag, ...],
) -> None:
    config = ModelingReadinessConfig(
        accepted_quality_flags=accepted_flags,
    )

    analyzer = ModelingReadinessAnalyzer(config)

    expected = analyzer.analyze(integration_records)

    loaded = read_canonical_laps(persisted_dataset)

    actual = analyzer.analyze(loaded)

    assert actual == expected


def test_missing_lap_time_remains_ineligible(
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    missing = next(record for record in loaded if record.lap_time_seconds is None)

    assert missing.lap_number == 3
    assert missing.quality_flag == QualityFlag.MISSING

    config = ModelingReadinessConfig(
        accepted_quality_flags=tuple(QualityFlag),
    )

    generator = RacePaceFeatureGenerator(config)

    features = generator.generate_features(loaded)

    assert not any(feature.source_record_id == missing.source_record_id for feature in features)


def test_missing_position_remains_eligible(
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(loaded)

    feature = next(
        feature for feature in features if feature.source_record_id == "2024:4:driver_a:4"
    )

    assert feature.current_position is None
    assert feature.previous_position is None
    assert feature.positions_gained is None
    assert feature.current_lap_time_seconds == 98.0


@pytest.mark.parametrize("quality_flag", list(QualityFlag))
def test_every_quality_flag_survives_persistence(
    tmp_path: Path,
    quality_flag: QualityFlag,
) -> None:
    record = _make_record(
        lap_number=1,
        quality_flag=quality_flag,
    )

    destination = tmp_path / "quality_flag_dataset"

    write_canonical_laps(
        [record],
        destination,
        source_acquisition="integration_test",
    )

    loaded = read_canonical_laps(destination)

    assert loaded == [record]
    assert loaded[0].quality_flag == quality_flag


def test_source_provenance_preserved(
    integration_records: list[CanonicalLapRecord],
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    for original, restored in zip(
        integration_records,
        loaded,
        strict=True,
    ):
        assert restored.source == original.source

        assert restored.source_record_id == original.source_record_id

        assert restored.retrieved_at == original.retrieved_at

        assert restored.quality_flag == original.quality_flag


def test_utc_timestamp_precision_preserved(
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    expected = datetime(
        2026,
        9,
        22,
        6,
        1,
        21,
        123456,
        tzinfo=UTC,
    )

    for record in loaded:
        assert record.retrieved_at == expected
        assert record.retrieved_at.utcoffset() == timedelta(0)
        assert record.retrieved_at.microsecond == 123456


def test_historical_gap_semantics_preserved(
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(loaded)

    driver_features = {
        feature.lap_number: feature
        for feature in features
        if feature.season == 2024 and feature.round == 4 and feature.driver_id == "driver_a"
    }

    assert set(driver_features) == {1, 2, 4, 5, 7, 9, 10, 11}

    for lap_number in (1, 4, 7, 9):
        feature = driver_features[lap_number]

        assert feature.consecutive_history_laps == 1
        assert feature.previous_lap_time_seconds is None
        assert feature.rolling_mean_3 is None
        assert feature.rolling_mean_5 is None

    assert driver_features[11].consecutive_history_laps == 3

    assert driver_features[11].personal_best_so_far == 94.0


def test_custom_policy_preserves_derived_history(
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    config = ModelingReadinessConfig(
        accepted_quality_flags=(
            QualityFlag.VALID,
            QualityFlag.DERIVED,
        ),
    )

    generator = RacePaceFeatureGenerator(config)

    features = generator.generate_features(loaded)

    driver_features = {
        feature.lap_number: feature
        for feature in features
        if feature.season == 2024 and feature.round == 4 and feature.driver_id == "driver_a"
    }

    assert driver_features[8].quality_flag == QualityFlag.DERIVED

    assert driver_features[8].consecutive_history_laps == 2

    assert driver_features[9].consecutive_history_laps == 3

    assert driver_features[11].consecutive_history_laps == 5

    assert driver_features[11].personal_best_so_far == 93.0

    assert driver_features[11].rolling_mean_5 is not None


def test_race_driver_isolation_after_persistence(
    persisted_dataset: Path,
) -> None:
    loaded = read_canonical_laps(persisted_dataset)

    generator = RacePaceFeatureGenerator()

    all_features = generator.generate_features(loaded)

    all_training = generator.generate_training_records(loaded)

    groups = {
        (
            record.season,
            record.round,
            record.driver_id,
        )
        for record in loaded
    }

    assert len(groups) == 4

    for group in sorted(groups):
        isolated_records = [
            record
            for record in loaded
            if (
                record.season,
                record.round,
                record.driver_id,
            )
            == group
        ]

        expected_features = [
            feature
            for feature in all_features
            if (
                feature.season,
                feature.round,
                feature.driver_id,
            )
            == group
        ]

        expected_training = [
            row
            for row in all_training
            if (
                row.features.season,
                row.features.round,
                row.features.driver_id,
            )
            == group
        ]

        assert generator.generate_features(isolated_records) == expected_features

        assert generator.generate_training_records(isolated_records) == expected_training


@pytest.mark.parametrize(
    ("corruption", "expected_error"),
    [
        ("checksum", "checksum"),
        ("record_count", "record_count"),
        ("schema_version", "schema version"),
        ("missing_manifest", "Missing dataset manifest"),
        ("missing_parquet", "Missing Parquet dataset"),
    ],
)
def test_corrupted_dataset_blocks_feature_generation(
    persisted_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
    expected_error: str,
) -> None:
    parquet_path = persisted_dataset / "laps.parquet"

    manifest_path = persisted_dataset / "manifest.json"

    if corruption == "checksum":
        parquet_path.write_bytes(parquet_path.read_bytes() + b"tampered")

    elif corruption == "missing_manifest":
        manifest_path.unlink()

    elif corruption == "missing_parquet":
        parquet_path.unlink()

    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if corruption == "record_count":
            manifest["record_count"] = 999

        elif corruption == "schema_version":
            manifest["schema_version"] = "999.0.0"

        manifest_path.write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )

    def unexpected_generation(
        *args: object,
        **kwargs: object,
    ) -> None:
        pytest.fail("Feature generation must not receive " "an invalid persisted dataset.")

    monkeypatch.setattr(
        RacePaceFeatureGenerator,
        "generate_features",
        unexpected_generation,
    )

    generator = RacePaceFeatureGenerator()

    with pytest.raises(
        CanonicalDatasetError,
        match=expected_error,
    ):
        generator.generate_features(read_canonical_laps(persisted_dataset))


def test_pipeline_preserves_inputs_and_artifacts(
    integration_records: list[CanonicalLapRecord],
    persisted_dataset: Path,
) -> None:
    original_payloads = [record.model_dump_json() for record in integration_records]

    paths = (
        persisted_dataset / "laps.parquet",
        persisted_dataset / "manifest.json",
    )

    original_artifacts = {path: path.read_bytes() for path in paths}

    loaded = read_canonical_laps(persisted_dataset)

    loaded_payloads = [record.model_dump_json() for record in loaded]

    CanonicalLapQualityAnalyzer().analyze(loaded)

    ModelingReadinessAnalyzer().analyze(loaded)

    generator = RacePaceFeatureGenerator()

    generator.generate_features(loaded)

    generator.generate_training_records(loaded)

    assert [record.model_dump_json() for record in integration_records] == original_payloads

    assert [record.model_dump_json() for record in loaded] == loaded_payloads

    for path, original_bytes in original_artifacts.items():
        assert path.read_bytes() == original_bytes
