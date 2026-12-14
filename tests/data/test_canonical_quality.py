from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.data.validation.canonical_quality import (
    CANONICAL_QUALITY_REPORT_VERSION,
    AnomalyDetectionConfig,
    CanonicalLapQualityAnalyzer,
    CanonicalLapQualityReport,
)


def _make_record(
    *,
    season: int = 2024,
    race_round: int = 4,
    driver_id: str = "max_verstappen",
    lap_number: int = 1,
    lap_time_seconds: float | None = 95.0,
    position: int | None = 1,
    source: str = "jolpica",
    quality_flag: QualityFlag = QualityFlag.VALID,
) -> CanonicalLapRecord:
    """Create a synthetic canonical lap record for testing."""

    return CanonicalLapRecord(
        season=season,
        round=race_round,
        driver_id=driver_id,
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        position=position,
        source=source,
        source_record_id=(f"{season}:{race_round}:{driver_id}:{lap_number}"),
        retrieved_at=datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
        quality_flag=quality_flag,
    )


def test_empty_dataset() -> None:
    report = CanonicalLapQualityAnalyzer().analyze([])

    assert report.report_version == CANONICAL_QUALITY_REPORT_VERSION

    assert report.overview.total_records == 0
    assert report.overview.unique_races == 0
    assert report.overview.unique_drivers == 0
    assert report.overview.unique_sources == 0
    assert report.overview.races == ()
    assert report.overview.sources == ()
    assert report.overview.min_lap_number is None
    assert report.overview.max_lap_number is None

    assert report.completeness.missing_lap_times == 0
    assert report.completeness.missing_positions == 0
    assert report.completeness.missing_lap_time_percentage == 0.0
    assert report.completeness.missing_position_percentage == 0.0

    assert report.integrity.duplicate_key_count == 0
    assert report.integrity.excess_duplicate_records == 0
    assert report.integrity.non_finite_lap_time_count == 0
    assert report.integrity.non_positive_lap_time_count == 0

    assert report.lap_time_statistics.count == 0
    assert report.lap_time_statistics.mean is None

    assert report.driver_quality == ()
    assert report.race_anomalies == ()

    assert report.quality_flag_counts == {flag: 0 for flag in QualityFlag}


def test_dataset_overview() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(
            driver_id="leclerc",
            lap_number=1,
            source="secondary",
        ),
        _make_record(
            race_round=5,
            lap_number=3,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    overview = report.overview

    assert overview.total_records == 4
    assert overview.unique_races == 2
    assert overview.unique_drivers == 2
    assert overview.unique_sources == 2

    assert overview.sources == ("jolpica", "secondary")

    assert [(race.season, race.round) for race in overview.races] == [(2024, 4), (2024, 5)]

    assert overview.min_lap_number == 1
    assert overview.max_lap_number == 3


def test_missing_value_counts_and_percentages() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(
            lap_number=2,
            lap_time_seconds=None,
        ),
        _make_record(
            lap_number=3,
            position=None,
        ),
        _make_record(
            lap_number=4,
            lap_time_seconds=None,
            position=None,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    completeness = report.completeness

    assert completeness.missing_lap_times == 2
    assert completeness.missing_positions == 2

    assert completeness.missing_lap_time_percentage == 50.0
    assert completeness.missing_position_percentage == 50.0

    assert report.lap_time_statistics.count == 2


def test_quality_flag_distribution() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(
            lap_number=3,
            quality_flag=QualityFlag.SUSPECT,
        ),
        _make_record(
            lap_number=4,
            quality_flag=QualityFlag.DERIVED,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    counts = report.quality_flag_counts

    assert counts[QualityFlag.VALID] == 2
    assert counts[QualityFlag.SUSPECT] == 1
    assert counts[QualityFlag.DERIVED] == 1

    assert counts[QualityFlag.MISSING] == 0
    assert counts[QualityFlag.CONFLICTING] == 0
    assert counts[QualityFlag.INTERPOLATED] == 0
    assert counts[QualityFlag.UNAVAILABLE] == 0

    assert sum(counts.values()) == len(records)
    assert set(counts) == set(QualityFlag)


def test_duplicate_logical_keys() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=1),
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=2),
        _make_record(lap_number=3),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    integrity = report.integrity

    assert integrity.duplicate_key_count == 2
    assert integrity.excess_duplicate_records == 3

    assert len(integrity.duplicate_keys) == 2

    first, second = integrity.duplicate_keys

    assert first.key.lap_number == 1
    assert first.occurrences == 3

    assert second.key.lap_number == 2
    assert second.occurrences == 2


def test_same_lap_in_different_races_is_not_duplicate() -> None:
    records = [
        _make_record(season=2024, race_round=4),
        _make_record(season=2024, race_round=5),
        _make_record(season=2025, race_round=4),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.overview.unique_races == 3
    assert report.integrity.duplicate_key_count == 0
    assert report.integrity.excess_duplicate_records == 0
    assert len(report.driver_quality) == 3


def test_duplicate_keys_across_sources() -> None:
    records = [
        _make_record(source="jolpica"),
        _make_record(source="secondary"),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.overview.unique_sources == 2
    assert report.integrity.duplicate_key_count == 1
    assert report.integrity.excess_duplicate_records == 1


def test_invalid_numeric_lap_times() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2).model_copy(update={"lap_time_seconds": float("inf")}),
        _make_record(lap_number=3).model_copy(update={"lap_time_seconds": float("nan")}),
        _make_record(lap_number=4).model_copy(update={"lap_time_seconds": 0.0}),
        _make_record(lap_number=5).model_copy(update={"lap_time_seconds": -10.0}),
        _make_record(
            lap_number=6,
            lap_time_seconds=None,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.integrity.non_finite_lap_time_count == 2
    assert report.integrity.non_positive_lap_time_count == 2

    assert report.completeness.missing_lap_times == 1

    assert report.lap_time_statistics.count == 1
    assert report.lap_time_statistics.mean == 95.0


def test_lap_time_statistics() -> None:
    records = [
        _make_record(
            lap_number=index,
            lap_time_seconds=lap_time,
        )
        for index, lap_time in enumerate(
            [90.0, 91.0, 92.0, 93.0, 94.0],
            start=1,
        )
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    stats = report.lap_time_statistics

    assert stats.count == 5
    assert stats.minimum == 90.0
    assert stats.maximum == 94.0
    assert stats.mean == 92.0
    assert stats.median == 92.0

    assert stats.standard_deviation == pytest.approx(1.4142135623730951)

    assert stats.percentile_25 == 91.0
    assert stats.percentile_75 == 93.0
    assert stats.percentile_95 == pytest.approx(93.8)


def test_single_lap_statistics() -> None:
    report = CanonicalLapQualityAnalyzer().analyze([_make_record(lap_time_seconds=90.0)])

    stats = report.lap_time_statistics

    assert stats.count == 1
    assert stats.minimum == 90.0
    assert stats.maximum == 90.0
    assert stats.mean == 90.0
    assert stats.median == 90.0
    assert stats.standard_deviation == 0.0
    assert stats.percentile_25 == 90.0
    assert stats.percentile_75 == 90.0
    assert stats.percentile_95 == 90.0


def test_no_usable_lap_times() -> None:
    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=None,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=None,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    stats = report.lap_time_statistics

    assert stats.count == 0
    assert stats.minimum is None
    assert stats.maximum is None
    assert stats.mean is None
    assert stats.median is None
    assert stats.standard_deviation is None
    assert stats.percentile_25 is None
    assert stats.percentile_75 is None
    assert stats.percentile_95 is None


def test_statistics_include_all_quality_flags() -> None:
    records = [
        _make_record(
            lap_number=1,
            lap_time_seconds=90.0,
        ),
        _make_record(
            lap_number=2,
            lap_time_seconds=100.0,
            quality_flag=QualityFlag.SUSPECT,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.lap_time_statistics.count == 2
    assert report.lap_time_statistics.mean == 95.0


def test_driver_internal_lap_gaps() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
        _make_record(lap_number=4),
        _make_record(lap_number=6),
        _make_record(lap_number=6),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert len(report.driver_quality) == 1

    driver = report.driver_quality[0]

    assert driver.total_records == 5
    assert driver.unique_laps == 4
    assert driver.first_lap == 1
    assert driver.last_lap == 6
    assert driver.internal_lap_gaps == (3, 5)


def test_driver_groups_are_race_aware() -> None:
    records = [
        _make_record(race_round=4, lap_number=1),
        _make_record(race_round=4, lap_number=2),
        _make_record(race_round=5, lap_number=10),
        _make_record(
            race_round=4,
            driver_id="leclerc",
            lap_number=1,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert len(report.driver_quality) == 3

    groups = {
        (summary.season, summary.round, summary.driver_id): summary
        for summary in report.driver_quality
    }

    first = groups[(2024, 4, "max_verstappen")]
    second = groups[(2024, 5, "max_verstappen")]

    assert first.total_records == 2
    assert first.internal_lap_gaps == ()

    assert second.total_records == 1
    assert second.first_lap == 10
    assert second.internal_lap_gaps == ()

    assert sum(summary.total_records for summary in report.driver_quality) == len(records)


def test_driver_missing_values() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(
            lap_number=2,
            lap_time_seconds=None,
            position=None,
        ),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    driver = report.driver_quality[0]

    assert driver.total_records == 2
    assert driver.missing_lap_times == 1
    assert driver.missing_positions == 1
    assert driver.lap_time_statistics.count == 1


def test_high_and_low_anomalies() -> None:
    lap_times = [
        10.0,
        90.0,
        91.0,
        92.0,
        93.0,
        94.0,
        95.0,
        96.0,
        97.0,
        200.0,
    ]

    records = [
        _make_record(
            lap_number=index,
            lap_time_seconds=lap_time,
        )
        for index, lap_time in enumerate(lap_times, start=1)
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    summary = report.race_anomalies[0]

    assert summary.detection_performed is True
    assert summary.skip_reason is None

    assert summary.usable_lap_time_count == 10
    assert summary.anomaly_count == 2
    assert summary.anomaly_percentage == 20.0

    assert summary.percentile_25 == 91.25
    assert summary.percentile_75 == 95.75
    assert summary.interquartile_range == 4.5
    assert summary.lower_threshold == 84.5
    assert summary.upper_threshold == 102.5

    low, high = summary.anomalies

    assert low.direction == "LOW"
    assert low.lap_number == 1
    assert low.lap_time_seconds == 10.0
    assert low.threshold_seconds == 84.5

    assert high.direction == "HIGH"
    assert high.lap_number == 10
    assert high.lap_time_seconds == 200.0
    assert high.threshold_seconds == 102.5

    assert high.quality_flag == QualityFlag.VALID
    assert high.source == records[-1].source
    assert high.source_record_id == records[-1].source_record_id


def test_anomaly_detection_insufficient_sample() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    summary = report.race_anomalies[0]

    assert summary.detection_performed is False
    assert summary.skip_reason == "INSUFFICIENT_SAMPLE"
    assert summary.usable_lap_time_count == 2
    assert summary.anomaly_count == 0
    assert summary.anomalies == ()


def test_anomaly_detection_zero_iqr() -> None:
    records = [_make_record(lap_number=index) for index in range(1, 11)]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    summary = report.race_anomalies[0]

    assert summary.detection_performed is False
    assert summary.skip_reason == "ZERO_IQR"
    assert summary.interquartile_range == 0.0
    assert summary.anomaly_count == 0


def test_anomaly_detection_is_race_aware() -> None:
    records = [
        _make_record(
            race_round=race_round,
            lap_number=index,
            lap_time_seconds=base_time + index,
        )
        for race_round, base_time in [(4, 90.0), (5, 150.0)]
        for index in range(1, 11)
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert len(report.race_anomalies) == 2

    first, second = report.race_anomalies

    assert first.round == 4
    assert second.round == 5

    assert first.detection_performed is True
    assert second.detection_performed is True

    assert first.anomaly_count == 0
    assert second.anomaly_count == 0

    assert first.upper_threshold is not None
    assert second.lower_threshold is not None

    assert first.upper_threshold < second.lower_threshold


def test_custom_anomaly_configuration() -> None:
    records = [
        _make_record(
            lap_number=index,
            lap_time_seconds=lap_time,
        )
        for index, lap_time in enumerate(
            [90.0, 91.0, 92.0, 110.0],
            start=1,
        )
    ]

    config = AnomalyDetectionConfig(
        iqr_multiplier=3.0,
        minimum_sample_size=4,
    )

    report = CanonicalLapQualityAnalyzer(anomaly_config=config).analyze(records)

    assert report.anomaly_config == config

    summary = report.race_anomalies[0]

    assert summary.detection_performed is True
    assert summary.skip_reason is None

    assert summary.usable_lap_time_count == 4

    assert summary.percentile_25 == pytest.approx(90.75)
    assert summary.percentile_75 == pytest.approx(96.5)

    assert summary.interquartile_range == pytest.approx(5.75)

    assert summary.lower_threshold == pytest.approx(73.5)
    assert summary.upper_threshold == pytest.approx(113.75)

    assert summary.anomaly_count == 0
    assert summary.anomaly_percentage == 0.0
    assert summary.anomalies == ()

    default_multiplier_report = CanonicalLapQualityAnalyzer(
        anomaly_config=AnomalyDetectionConfig(
            iqr_multiplier=1.5,
            minimum_sample_size=4,
        )
    ).analyze(records)

    default_summary = default_multiplier_report.race_anomalies[0]

    assert default_summary.detection_performed is True
    assert default_summary.upper_threshold == pytest.approx(105.125)
    assert default_summary.anomaly_count == 1
    assert default_summary.anomalies[0].lap_time_seconds == 110.0


def test_invalid_anomaly_configuration() -> None:
    with pytest.raises(ValidationError):
        AnomalyDetectionConfig(iqr_multiplier=0.0)

    with pytest.raises(ValidationError):
        AnomalyDetectionConfig(iqr_multiplier=-1.0)

    with pytest.raises(ValidationError):
        AnomalyDetectionConfig(iqr_multiplier=float("inf"))

    with pytest.raises(ValidationError):
        AnomalyDetectionConfig(iqr_multiplier=float("nan"))

    with pytest.raises(ValidationError):
        AnomalyDetectionConfig(minimum_sample_size=3)


def test_report_json_round_trip() -> None:
    records = [
        _make_record(lap_number=1),
        _make_record(lap_number=2),
    ]

    report = CanonicalLapQualityAnalyzer().analyze(records)

    serialized = report.model_dump_json()

    restored = CanonicalLapQualityReport.model_validate_json(serialized)

    assert restored == report


def test_report_is_deterministic() -> None:
    records = [
        _make_record(
            lap_number=index,
            lap_time_seconds=90.0 + index,
        )
        for index in range(1, 11)
    ]

    records.append(
        _make_record(
            driver_id="leclerc",
            lap_number=1,
            lap_time_seconds=200.0,
        )
    )

    analyzer = CanonicalLapQualityAnalyzer()

    first = analyzer.analyze(records)
    second = analyzer.analyze(list(reversed(records)))

    assert first == second
    assert first.model_dump_json() == second.model_dump_json()


def test_analyzer_does_not_modify_input() -> None:
    records = [
        _make_record(lap_number=2),
        _make_record(lap_number=1),
    ]

    original = [record.model_dump(mode="json") for record in records]

    CanonicalLapQualityAnalyzer().analyze(records)

    assert [record.model_dump(mode="json") for record in records] == original
