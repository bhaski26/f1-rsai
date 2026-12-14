from __future__ import annotations

from datetime import UTC, datetime

import pytest

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.data.validation.canonical_quality import (
    AnomalyDetectionConfig,
    CanonicalLapQualityAnalyzer,
    CanonicalLapQualityReport,
)
from f1_rsai.features.readiness import ModelingReadinessConfig
from f1_rsai.features.schemas import RACE_PACE_NUMERIC_FEATURE_COLUMNS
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
        source="synthetic",
        source_record_id=(f"{season}:{race_round}:{driver_id}:{lap_number}"),
        retrieved_at=datetime(2024, 4, 7, 12, 0, tzinfo=UTC),
        quality_flag=quality_flag,
    )


@pytest.fixture
def anomaly_records() -> list[CanonicalLapRecord]:
    """Provide a history containing two statistical anomalies."""

    lap_times = [
        94.0,
        10.0,
        90.0,
        91.0,
        92.0,
        93.0,
        95.0,
        200.0,
        96.0,
        97.0,
    ]

    return [
        _make_record(
            lap_number=lap_number,
            lap_time_seconds=lap_time,
        )
        for lap_number, lap_time in enumerate(lap_times, start=1)
    ]


def test_quality_analysis_preserves_observations(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    original = [record.model_dump(mode="json") for record in anomaly_records]

    report = CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    assert report.overview.total_records == 10
    assert report.race_anomalies[0].anomaly_count == 2

    assert [record.model_dump(mode="json") for record in anomaly_records] == original


def test_quality_analysis_preserves_inference(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    generator = RacePaceFeatureGenerator()

    expected = generator.generate_features(anomaly_records)

    CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    actual = generator.generate_features(anomaly_records)

    assert len(actual) == 10
    assert actual == expected


def test_quality_analysis_preserves_training(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    generator = RacePaceFeatureGenerator()

    expected = generator.generate_training_records(anomaly_records)

    CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    actual = generator.generate_training_records(anomaly_records)

    assert len(actual) == 9
    assert actual == expected


@pytest.mark.parametrize(
    ("lap_number", "lap_time", "direction"),
    [
        (2, 10.0, "LOW"),
        (8, 200.0, "HIGH"),
    ],
)
def test_eligible_anomalies_remain_inference_features(
    anomaly_records: list[CanonicalLapRecord],
    lap_number: int,
    lap_time: float,
    direction: str,
) -> None:
    report = CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    anomaly = next(
        anomaly
        for anomaly in report.race_anomalies[0].anomalies
        if anomaly.lap_number == lap_number
    )

    features = RacePaceFeatureGenerator().generate_features(anomaly_records)

    feature = next(feature for feature in features if feature.lap_number == lap_number)

    assert anomaly.direction == direction
    assert anomaly.lap_time_seconds == lap_time
    assert feature.current_lap_time_seconds == lap_time
    assert feature.quality_flag == QualityFlag.VALID
    assert feature.source_record_id == anomaly.source_record_id
    assert feature.source == anomaly.source


@pytest.mark.parametrize(
    ("target_lap_number", "lap_time"),
    [
        (2, 10.0),
        (8, 200.0),
    ],
)
def test_eligible_anomalies_remain_training_targets(
    anomaly_records: list[CanonicalLapRecord],
    target_lap_number: int,
    lap_time: float,
) -> None:
    report = CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    anomaly = next(
        anomaly
        for anomaly in report.race_anomalies[0].anomalies
        if anomaly.lap_number == target_lap_number
    )

    training = RacePaceFeatureGenerator().generate_training_records(anomaly_records)

    row = next(row for row in training if row.target.target_lap_number == target_lap_number)

    assert row.features.lap_number == target_lap_number - 1
    assert row.target.target_lap_time_seconds == lap_time
    assert row.target.quality_flag == QualityFlag.VALID
    assert row.target.source_record_id == anomaly.source_record_id
    assert row.target.source == anomaly.source


@pytest.mark.parametrize(
    ("lap_number", "previous_time"),
    [
        (3, 10.0),
        (9, 200.0),
    ],
)
def test_anomalies_remain_in_historical_features(
    anomaly_records: list[CanonicalLapRecord],
    lap_number: int,
    previous_time: float,
) -> None:
    report = CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    assert report.race_anomalies[0].anomaly_count == 2

    features = RacePaceFeatureGenerator().generate_features(anomaly_records)

    feature = next(feature for feature in features if feature.lap_number == lap_number)

    assert feature.previous_lap_time_seconds == previous_time
    assert feature.consecutive_history_laps == lap_number

    expected_times = [
        record.lap_time_seconds for record in anomaly_records[lap_number - 3 : lap_number]
    ]

    assert all(value is not None for value in expected_times)

    expected_mean = sum(value for value in expected_times if value is not None) / 3

    assert feature.rolling_mean_3 == pytest.approx(expected_mean)


@pytest.mark.parametrize(
    ("multiplier", "expected_anomalies"),
    [
        (0.5, 2),
        (1.5, 2),
        (3.0, 2),
        (20.0, 1),
        (100.0, 0),
    ],
)
def test_anomaly_thresholds_do_not_change_features(
    anomaly_records: list[CanonicalLapRecord],
    multiplier: float,
    expected_anomalies: int,
) -> None:
    generator = RacePaceFeatureGenerator()

    expected_features = generator.generate_features(anomaly_records)

    expected_training = generator.generate_training_records(anomaly_records)

    config = AnomalyDetectionConfig(
        iqr_multiplier=multiplier,
        minimum_sample_size=10,
    )

    report = CanonicalLapQualityAnalyzer(anomaly_config=config).analyze(anomaly_records)

    assert report.race_anomalies[0].anomaly_count == expected_anomalies

    assert generator.generate_features(anomaly_records) == expected_features

    assert generator.generate_training_records(anomaly_records) == expected_training


@pytest.mark.parametrize(
    ("minimum_sample_size", "detection_performed"),
    [
        (4, True),
        (10, True),
        (11, False),
        (100, False),
    ],
)
def test_anomaly_sample_requirements_do_not_change_features(
    anomaly_records: list[CanonicalLapRecord],
    minimum_sample_size: int,
    detection_performed: bool,
) -> None:
    generator = RacePaceFeatureGenerator()

    expected_features = generator.generate_features(anomaly_records)

    expected_training = generator.generate_training_records(anomaly_records)

    config = AnomalyDetectionConfig(
        minimum_sample_size=minimum_sample_size,
    )

    report = CanonicalLapQualityAnalyzer(anomaly_config=config).analyze(anomaly_records)

    summary = report.race_anomalies[0]

    assert summary.detection_performed is detection_performed

    if detection_performed:
        assert summary.anomaly_count == 2
    else:
        assert summary.skip_reason == "INSUFFICIENT_SAMPLE"
        assert summary.anomaly_count == 0

    assert generator.generate_features(anomaly_records) == expected_features

    assert generator.generate_training_records(anomaly_records) == expected_training


def test_statistical_anomalies_do_not_change_quality_flags(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    report = CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    assert report.quality_flag_counts[QualityFlag.VALID] == 10
    assert report.quality_flag_counts[QualityFlag.SUSPECT] == 0

    assert all(
        anomaly.quality_flag == QualityFlag.VALID for anomaly in report.race_anomalies[0].anomalies
    )

    assert all(record.quality_flag == QualityFlag.VALID for record in anomaly_records)


@pytest.mark.parametrize(
    "quality_flag",
    list(QualityFlag),
)
def test_quality_policy_is_independent_of_anomaly_status(
    anomaly_records: list[CanonicalLapRecord],
    quality_flag: QualityFlag,
) -> None:
    records = list(anomaly_records)

    records[7] = records[7].model_copy(update={"quality_flag": quality_flag})

    report = CanonicalLapQualityAnalyzer().analyze(records)

    anomaly = next(
        anomaly for anomaly in report.race_anomalies[0].anomalies if anomaly.lap_number == 8
    )

    assert anomaly.direction == "HIGH"
    assert anomaly.quality_flag == quality_flag

    default_features = RacePaceFeatureGenerator().generate_features(records)

    default_training = RacePaceFeatureGenerator().generate_training_records(records)

    expected_eligible = quality_flag == QualityFlag.VALID

    assert any(feature.lap_number == 8 for feature in default_features) == expected_eligible

    assert any(row.target.target_lap_number == 8 for row in default_training) == expected_eligible

    custom_config = ModelingReadinessConfig(
        accepted_quality_flags=tuple(QualityFlag),
    )

    custom_generator = RacePaceFeatureGenerator(custom_config)

    assert len(custom_generator.generate_features(records)) == 10

    assert len(custom_generator.generate_training_records(records)) == 9


def test_missing_time_quality_and_eligibility_consistency(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    records = list(anomaly_records)

    records[4] = records[4].model_copy(update={"lap_time_seconds": None})

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.completeness.missing_lap_times == 1
    assert report.lap_time_statistics.count == 9

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    assert len(features) == 9
    assert len(training) == 7

    assert all(feature.lap_number != 5 for feature in features)

    assert all(
        row.features.lap_number != 5 and row.target.target_lap_number != 5 for row in training
    )

    lap_six = next(feature for feature in features if feature.lap_number == 6)

    assert lap_six.consecutive_history_laps == 1
    assert lap_six.previous_lap_time_seconds is None


def test_missing_position_quality_and_eligibility_consistency(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    records = list(anomaly_records)

    records[4] = records[4].model_copy(update={"position": None})

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.completeness.missing_positions == 1
    assert report.lap_time_statistics.count == 10

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    assert len(features) == 10
    assert len(training) == 9

    lap_five = next(feature for feature in features if feature.lap_number == 5)

    lap_six = next(feature for feature in features if feature.lap_number == 6)

    assert lap_five.current_position is None
    assert lap_five.positions_gained is None

    assert lap_six.previous_position is None
    assert lap_six.positions_gained is None
    assert lap_six.consecutive_history_laps == 6


@pytest.mark.parametrize(
    "duplicate_lap_number",
    [2, 5, 8],
)
def test_duplicate_quality_and_eligibility_consistency(
    anomaly_records: list[CanonicalLapRecord],
    duplicate_lap_number: int,
) -> None:
    records = list(anomaly_records)

    records.append(records[duplicate_lap_number - 1])

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.integrity.duplicate_key_count == 1
    assert report.integrity.excess_duplicate_records == 1

    duplicate = report.integrity.duplicate_keys[0]

    assert duplicate.key.lap_number == duplicate_lap_number
    assert duplicate.occurrences == 2

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    assert len(features) == 9
    assert len(training) == 7

    assert all(feature.lap_number != duplicate_lap_number for feature in features)

    assert all(
        row.features.lap_number != duplicate_lap_number
        and row.target.target_lap_number != duplicate_lap_number
        for row in training
    )


@pytest.mark.parametrize(
    ("invalid_time", "non_finite", "non_positive"),
    [
        (float("inf"), 1, 0),
        (float("-inf"), 1, 0),
        (float("nan"), 1, 0),
        (0.0, 0, 1),
        (-10.0, 0, 1),
    ],
)
def test_invalid_time_quality_and_eligibility_consistency(
    anomaly_records: list[CanonicalLapRecord],
    invalid_time: float,
    non_finite: int,
    non_positive: int,
) -> None:
    records = list(anomaly_records)

    records[4] = records[4].model_copy(update={"lap_time_seconds": invalid_time})

    report = CanonicalLapQualityAnalyzer().analyze(records)

    assert report.integrity.non_finite_lap_time_count == non_finite

    assert report.integrity.non_positive_lap_time_count == non_positive

    assert report.lap_time_statistics.count == 9

    generator = RacePaceFeatureGenerator()

    features = generator.generate_features(records)
    training = generator.generate_training_records(records)

    assert len(features) == 9
    assert len(training) == 7

    assert all(feature.lap_number != 5 for feature in features)

    assert all(
        row.features.lap_number != 5 and row.target.target_lap_number != 5 for row in training
    )


@pytest.mark.parametrize(
    ("season", "race_round"),
    [
        (2024, 5),
        (2025, 4),
        (2025, 5),
    ],
)
def test_quality_and_feature_race_isolation(
    anomaly_records: list[CanonicalLapRecord],
    season: int,
    race_round: int,
) -> None:
    other_race = [
        _make_record(
            season=season,
            race_round=race_round,
            lap_number=lap_number,
            lap_time_seconds=500.0 + lap_number,
        )
        for lap_number in range(1, 11)
    ]

    analyzer = CanonicalLapQualityAnalyzer()
    generator = RacePaceFeatureGenerator()

    expected_report = analyzer.analyze(anomaly_records)

    expected_features = generator.generate_features(anomaly_records)

    expected_training = generator.generate_training_records(anomaly_records)

    combined = anomaly_records + other_race

    actual_report = analyzer.analyze(combined)

    original_race_summary = next(
        summary
        for summary in actual_report.race_anomalies
        if summary.season == 2024 and summary.round == 4
    )

    assert original_race_summary == expected_report.race_anomalies[0]

    actual_features = [
        feature
        for feature in generator.generate_features(combined)
        if feature.season == 2024 and feature.round == 4
    ]

    actual_training = [
        row
        for row in generator.generate_training_records(combined)
        if row.features.season == 2024 and row.features.round == 4
    ]

    assert actual_features == expected_features
    assert actual_training == expected_training


def test_future_anomaly_classification_does_not_change_prefix(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    prefix = anomaly_records[:4]

    analyzer = CanonicalLapQualityAnalyzer(
        anomaly_config=AnomalyDetectionConfig(
            minimum_sample_size=4,
        )
    )

    prefix_report = analyzer.analyze(prefix)
    complete_report = analyzer.analyze(anomaly_records)

    prefix_summary = prefix_report.race_anomalies[0]
    complete_summary = complete_report.race_anomalies[0]

    assert prefix_summary.detection_performed is True
    assert complete_summary.detection_performed is True

    assert prefix_summary.usable_lap_time_count == 4
    assert complete_summary.usable_lap_time_count == 10

    assert prefix_summary.anomaly_count == 1
    assert complete_summary.anomaly_count == 2

    assert prefix_summary.percentile_25 == pytest.approx(70.0)
    assert prefix_summary.percentile_75 == pytest.approx(91.75)

    assert prefix_summary.interquartile_range == pytest.approx(21.75)

    assert prefix_summary.lower_threshold == pytest.approx(37.375)

    assert prefix_summary.upper_threshold == pytest.approx(124.375)

    assert complete_summary.lower_threshold == pytest.approx(84.5)

    assert complete_summary.upper_threshold == pytest.approx(102.5)

    assert {anomaly.lap_number for anomaly in prefix_summary.anomalies} == {2}

    assert {anomaly.lap_number for anomaly in complete_summary.anomalies} == {2, 8}

    prefix_anomaly = prefix_summary.anomalies[0]

    complete_anomaly = next(
        anomaly for anomaly in complete_summary.anomalies if anomaly.lap_number == 2
    )

    assert prefix_anomaly.direction == "LOW"
    assert complete_anomaly.direction == "LOW"

    assert prefix_anomaly.threshold_seconds != complete_anomaly.threshold_seconds

    assert prefix_anomaly.quality_flag == complete_anomaly.quality_flag == QualityFlag.VALID

    generator = RacePaceFeatureGenerator()

    prefix_features = generator.generate_features(prefix)

    complete_features = generator.generate_features(anomaly_records)

    assert len(prefix_features) == 4
    assert len(complete_features) == 10

    assert prefix_features == complete_features[:4]

    prefix_training = generator.generate_training_records(prefix)

    complete_training = generator.generate_training_records(anomaly_records)

    assert len(prefix_training) == 3
    assert len(complete_training) == 9

    assert prefix_training == complete_training[:3]


def test_retrospective_quality_fields_are_not_predictors(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    report = CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    features = RacePaceFeatureGenerator().generate_features(anomaly_records)

    predictor_names = set(RACE_PACE_NUMERIC_FEATURE_COLUMNS)

    forbidden_names = {
        "anomaly_count",
        "anomaly_percentage",
        "direction",
        "threshold_seconds",
        "lower_threshold",
        "upper_threshold",
        "interquartile_range",
        "percentile_25",
        "percentile_75",
        "percentile_95",
        "quality_flag",
        "target_lap_number",
        "target_lap_time_seconds",
        "lap_time_statistics",
        "race_anomalies",
    }

    assert len(predictor_names) == 14
    assert predictor_names.isdisjoint(forbidden_names)

    assert report.race_anomalies[0].anomaly_count == 2

    for feature in features:
        payload = feature.model_dump()

        assert predictor_names.issubset(payload)

        predictors = {name: payload[name] for name in RACE_PACE_NUMERIC_FEATURE_COLUMNS}

        assert len(predictors) == 14
        assert set(predictors).isdisjoint(forbidden_names)


def test_quality_report_round_trip_preserves_feature_behavior(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    generator = RacePaceFeatureGenerator()

    expected_features = generator.generate_features(anomaly_records)

    expected_training = generator.generate_training_records(anomaly_records)

    report = CanonicalLapQualityAnalyzer().analyze(anomaly_records)

    restored = CanonicalLapQualityReport.model_validate_json(report.model_dump_json())

    assert restored == report

    assert generator.generate_features(anomaly_records) == expected_features

    assert generator.generate_training_records(anomaly_records) == expected_training


def test_quality_and_feature_order_independence(
    anomaly_records: list[CanonicalLapRecord],
) -> None:
    reversed_records = list(reversed(anomaly_records))

    analyzer = CanonicalLapQualityAnalyzer()
    generator = RacePaceFeatureGenerator()

    assert analyzer.analyze(anomaly_records) == analyzer.analyze(reversed_records)

    assert generator.generate_features(anomaly_records) == generator.generate_features(
        reversed_records
    )

    assert generator.generate_training_records(
        anomaly_records
    ) == generator.generate_training_records(reversed_records)
