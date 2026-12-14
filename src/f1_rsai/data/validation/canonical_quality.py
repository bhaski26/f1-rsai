from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.data.validation.jolpica_profile import find_internal_lap_gaps

CANONICAL_QUALITY_REPORT_VERSION = "1.0.0"


class QualityReportModel(BaseModel):
    """Base model for canonical data-quality reports."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


class RaceKey(QualityReportModel):
    """Identify a race within a championship season."""

    season: int = Field(ge=1950)
    round: int = Field(ge=1)


class LapKey(RaceKey):
    """Identify a unique canonical driver-lap observation."""

    driver_id: str = Field(min_length=1)
    lap_number: int = Field(ge=1)


class DatasetOverview(QualityReportModel):
    """Describe the overall scope of a canonical dataset."""

    total_records: int = Field(ge=0)
    unique_races: int = Field(ge=0)
    unique_drivers: int = Field(ge=0)
    unique_sources: int = Field(ge=0)

    races: tuple[RaceKey, ...]
    sources: tuple[str, ...]

    min_lap_number: int | None = Field(default=None, ge=1)
    max_lap_number: int | None = Field(default=None, ge=1)


class CompletenessSummary(QualityReportModel):
    """Summarize missing canonical observations."""

    missing_lap_times: int = Field(ge=0)
    missing_positions: int = Field(ge=0)

    missing_lap_time_percentage: float = Field(ge=0, le=100)
    missing_position_percentage: float = Field(ge=0, le=100)


class DuplicateLapKey(QualityReportModel):
    """Describe a repeated canonical logical key."""

    key: LapKey
    occurrences: int = Field(ge=2)


class IntegritySummary(QualityReportModel):
    """Summarize structural integrity problems."""

    duplicate_key_count: int = Field(ge=0)
    excess_duplicate_records: int = Field(ge=0)

    duplicate_keys: tuple[DuplicateLapKey, ...]

    non_finite_lap_time_count: int = Field(ge=0)
    non_positive_lap_time_count: int = Field(ge=0)


class LapTimeStatistics(QualityReportModel):
    """Descriptive statistics for usable lap times."""

    count: int = Field(ge=0)

    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None

    standard_deviation: float | None = None

    percentile_25: float | None = None
    percentile_75: float | None = None
    percentile_95: float | None = None


class DriverLapQuality(RaceKey):
    """Describe one driver's observations within one race."""

    driver_id: str = Field(min_length=1)

    total_records: int = Field(ge=1)
    unique_laps: int = Field(ge=1)

    first_lap: int = Field(ge=1)
    last_lap: int = Field(ge=1)

    internal_lap_gaps: tuple[int, ...]

    missing_lap_times: int = Field(ge=0)
    missing_positions: int = Field(ge=0)

    lap_time_statistics: LapTimeStatistics


class AnomalyDetectionConfig(QualityReportModel):
    """Configuration for race-level statistical anomaly detection."""

    iqr_multiplier: float = Field(
        default=1.5,
        gt=0,
        allow_inf_nan=False,
    )

    minimum_sample_size: int = Field(
        default=10,
        ge=4,
    )


class LapTimeAnomaly(LapKey):
    """Describe a statistically unusual lap-time observation."""

    lap_time_seconds: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    source: str
    source_record_id: str

    quality_flag: QualityFlag

    direction: Literal["LOW", "HIGH"]

    threshold_seconds: float


class RaceAnomalySummary(RaceKey):
    """Summarize statistical anomalies within one race."""

    usable_lap_time_count: int = Field(ge=0)

    detection_performed: bool

    skip_reason: (
        Literal[
            "INSUFFICIENT_SAMPLE",
            "ZERO_IQR",
        ]
        | None
    ) = None

    percentile_25: float | None = None
    percentile_75: float | None = None

    interquartile_range: float | None = None

    lower_threshold: float | None = None
    upper_threshold: float | None = None

    anomaly_count: int = Field(ge=0)

    anomaly_percentage: float = Field(
        ge=0,
        le=100,
    )

    anomalies: tuple[LapTimeAnomaly, ...]


class CanonicalLapQualityReport(QualityReportModel):
    """Structured quality report for canonical lap observations."""

    report_version: str = CANONICAL_QUALITY_REPORT_VERSION

    overview: DatasetOverview
    completeness: CompletenessSummary
    integrity: IntegritySummary

    quality_flag_counts: dict[QualityFlag, int]

    lap_time_statistics: LapTimeStatistics

    driver_quality: tuple[DriverLapQuality, ...]

    anomaly_config: AnomalyDetectionConfig

    race_anomalies: tuple[RaceAnomalySummary, ...]


def _percentage(count: int, total: int) -> float:
    """Calculate a percentage, handling empty datasets safely."""

    if total == 0:
        return 0.0

    return count / total * 100.0


def _build_dataset_overview(
    records: Sequence[CanonicalLapRecord],
) -> DatasetOverview:
    """Summarize the scope of a canonical lap dataset."""

    race_keys = sorted({(record.season, record.round) for record in records})

    drivers = {record.driver_id for record in records}
    sources = tuple(sorted({record.source for record in records}))

    lap_numbers = [record.lap_number for record in records]

    return DatasetOverview(
        total_records=len(records),
        unique_races=len(race_keys),
        unique_drivers=len(drivers),
        unique_sources=len(sources),
        races=tuple(RaceKey(season=season, round=race_round) for season, race_round in race_keys),
        sources=sources,
        min_lap_number=min(lap_numbers) if lap_numbers else None,
        max_lap_number=max(lap_numbers) if lap_numbers else None,
    )


def _build_completeness_summary(
    records: Sequence[CanonicalLapRecord],
) -> CompletenessSummary:
    """Measure missing canonical observations."""

    total_records = len(records)

    missing_lap_times = sum(record.lap_time_seconds is None for record in records)

    missing_positions = sum(record.position is None for record in records)

    return CompletenessSummary(
        missing_lap_times=missing_lap_times,
        missing_positions=missing_positions,
        missing_lap_time_percentage=_percentage(
            missing_lap_times,
            total_records,
        ),
        missing_position_percentage=_percentage(
            missing_positions,
            total_records,
        ),
    )


def _build_integrity_summary(
    records: Sequence[CanonicalLapRecord],
) -> IntegritySummary:
    """Identify duplicate keys and invalid numerical observations."""

    key_counts = Counter(
        (
            record.season,
            record.round,
            record.driver_id,
            record.lap_number,
        )
        for record in records
    )

    duplicate_keys = tuple(
        DuplicateLapKey(
            key=LapKey(
                season=season,
                round=race_round,
                driver_id=driver_id,
                lap_number=lap_number,
            ),
            occurrences=count,
        )
        for (
            season,
            race_round,
            driver_id,
            lap_number,
        ), count in sorted(key_counts.items())
        if count > 1
    )

    non_finite_count = 0
    non_positive_count = 0

    for record in records:
        lap_time = record.lap_time_seconds

        if lap_time is None:
            continue

        if not math.isfinite(lap_time):
            non_finite_count += 1
        elif lap_time <= 0:
            non_positive_count += 1

    return IntegritySummary(
        duplicate_key_count=len(duplicate_keys),
        excess_duplicate_records=sum(duplicate.occurrences - 1 for duplicate in duplicate_keys),
        duplicate_keys=duplicate_keys,
        non_finite_lap_time_count=non_finite_count,
        non_positive_lap_time_count=non_positive_count,
    )


def _build_quality_flag_counts(
    records: Sequence[CanonicalLapRecord],
) -> dict[QualityFlag, int]:
    """Count observations for every supported quality flag."""

    counts = Counter(record.quality_flag for record in records)

    return {flag: counts[flag] for flag in QualityFlag}


def _extract_usable_lap_times(
    records: Sequence[CanonicalLapRecord],
) -> list[float]:
    """Extract finite, positive lap times from canonical records."""

    lap_times: list[float] = []

    for record in records:
        lap_time = record.lap_time_seconds

        if lap_time is None:
            continue

        if not math.isfinite(lap_time):
            continue

        if lap_time <= 0:
            continue

        lap_times.append(lap_time)

    return lap_times


def _percentile(
    values: Sequence[float],
    percentile: float,
) -> float | None:
    """Calculate a percentile using linear interpolation."""

    if not 0 <= percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    if not values:
        return None

    sorted_values = sorted(values)

    if len(sorted_values) == 1:
        return sorted_values[0]

    rank = (len(sorted_values) - 1) * (percentile / 100.0)

    lower_index = math.floor(rank)
    upper_index = math.ceil(rank)

    if lower_index == upper_index:
        return sorted_values[lower_index]

    fraction = rank - lower_index

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]

    return lower_value + fraction * (upper_value - lower_value)


def _build_lap_time_statistics(
    records: Sequence[CanonicalLapRecord],
) -> LapTimeStatistics:
    """Calculate descriptive statistics for usable lap times."""

    lap_times = _extract_usable_lap_times(records)

    if not lap_times:
        return LapTimeStatistics(count=0)

    return LapTimeStatistics(
        count=len(lap_times),
        minimum=min(lap_times),
        maximum=max(lap_times),
        mean=statistics.mean(lap_times),
        median=statistics.median(lap_times),
        standard_deviation=statistics.pstdev(lap_times),
        percentile_25=_percentile(lap_times, 25),
        percentile_75=_percentile(lap_times, 75),
        percentile_95=_percentile(lap_times, 95),
    )


def _build_driver_quality(
    records: Sequence[CanonicalLapRecord],
) -> tuple[DriverLapQuality, ...]:
    """Build driver-level quality summaries within each race."""

    grouped_records: dict[
        tuple[int, int, str],
        list[CanonicalLapRecord],
    ] = defaultdict(list)

    for record in records:
        key = (
            record.season,
            record.round,
            record.driver_id,
        )

        grouped_records[key].append(record)

    summaries: list[DriverLapQuality] = []

    for (
        season,
        race_round,
        driver_id,
    ), driver_records in sorted(grouped_records.items()):
        lap_numbers = sorted({record.lap_number for record in driver_records})

        summary = DriverLapQuality(
            season=season,
            round=race_round,
            driver_id=driver_id,
            total_records=len(driver_records),
            unique_laps=len(lap_numbers),
            first_lap=lap_numbers[0],
            last_lap=lap_numbers[-1],
            internal_lap_gaps=tuple(find_internal_lap_gaps(lap_numbers)),
            missing_lap_times=sum(record.lap_time_seconds is None for record in driver_records),
            missing_positions=sum(record.position is None for record in driver_records),
            lap_time_statistics=_build_lap_time_statistics(driver_records),
        )

        summaries.append(summary)

    return tuple(summaries)


def _build_race_anomalies(
    records: Sequence[CanonicalLapRecord],
    config: AnomalyDetectionConfig,
) -> tuple[RaceAnomalySummary, ...]:
    """Identify statistical lap-time anomalies independently per race."""

    grouped_records: dict[
        tuple[int, int],
        list[CanonicalLapRecord],
    ] = defaultdict(list)

    for record in records:
        grouped_records[(record.season, record.round)].append(record)

    summaries: list[RaceAnomalySummary] = []

    for (season, race_round), race_records in sorted(grouped_records.items()):
        lap_times = _extract_usable_lap_times(race_records)

        usable_count = len(lap_times)

        if usable_count < config.minimum_sample_size:
            summaries.append(
                RaceAnomalySummary(
                    season=season,
                    round=race_round,
                    usable_lap_time_count=usable_count,
                    detection_performed=False,
                    skip_reason="INSUFFICIENT_SAMPLE",
                    anomaly_count=0,
                    anomaly_percentage=0.0,
                    anomalies=(),
                )
            )

            continue

        q1 = _percentile(lap_times, 25)
        q3 = _percentile(lap_times, 75)

        if q1 is None or q3 is None:
            raise RuntimeError("Unable to calculate race quartiles.")

        iqr = q3 - q1

        if iqr == 0:
            summaries.append(
                RaceAnomalySummary(
                    season=season,
                    round=race_round,
                    usable_lap_time_count=usable_count,
                    detection_performed=False,
                    skip_reason="ZERO_IQR",
                    percentile_25=q1,
                    percentile_75=q3,
                    interquartile_range=iqr,
                    anomaly_count=0,
                    anomaly_percentage=0.0,
                    anomalies=(),
                )
            )

            continue

        lower_threshold = q1 - config.iqr_multiplier * iqr

        upper_threshold = q3 + config.iqr_multiplier * iqr

        anomalies: list[LapTimeAnomaly] = []

        for record in race_records:
            lap_time = record.lap_time_seconds

            if lap_time is None:
                continue

            if not math.isfinite(lap_time):
                continue

            if lap_time <= 0:
                continue

            direction: Literal["LOW", "HIGH"]

            if lap_time < lower_threshold:
                direction = "LOW"
                threshold = lower_threshold

            elif lap_time > upper_threshold:
                direction = "HIGH"
                threshold = upper_threshold

            else:
                continue

            anomalies.append(
                LapTimeAnomaly(
                    season=record.season,
                    round=record.round,
                    driver_id=record.driver_id,
                    lap_number=record.lap_number,
                    lap_time_seconds=lap_time,
                    source=record.source,
                    source_record_id=record.source_record_id,
                    quality_flag=record.quality_flag,
                    direction=direction,
                    threshold_seconds=threshold,
                )
            )

        anomalies.sort(
            key=lambda anomaly: (
                anomaly.lap_number,
                anomaly.driver_id,
                anomaly.source,
                anomaly.source_record_id,
                anomaly.lap_time_seconds,
                anomaly.quality_flag.value,
            )
        )

        summaries.append(
            RaceAnomalySummary(
                season=season,
                round=race_round,
                usable_lap_time_count=usable_count,
                detection_performed=True,
                percentile_25=q1,
                percentile_75=q3,
                interquartile_range=iqr,
                lower_threshold=lower_threshold,
                upper_threshold=upper_threshold,
                anomaly_count=len(anomalies),
                anomaly_percentage=_percentage(
                    len(anomalies),
                    usable_count,
                ),
                anomalies=tuple(anomalies),
            )
        )

    return tuple(summaries)


class CanonicalLapQualityAnalyzer:
    """Analyze canonical lap records without modifying the observations."""

    def __init__(
        self,
        anomaly_config: AnomalyDetectionConfig | None = None,
    ) -> None:
        """Initialize the analyzer with optional anomaly settings."""

        self._anomaly_config = (
            anomaly_config if anomaly_config is not None else AnomalyDetectionConfig()
        )

    def analyze(
        self,
        records: Sequence[CanonicalLapRecord],
    ) -> CanonicalLapQualityReport:
        """Build a complete canonical lap-data quality report."""

        return CanonicalLapQualityReport(
            overview=_build_dataset_overview(records),
            completeness=_build_completeness_summary(records),
            integrity=_build_integrity_summary(records),
            quality_flag_counts=_build_quality_flag_counts(records),
            lap_time_statistics=_build_lap_time_statistics(records),
            driver_quality=_build_driver_quality(records),
            anomaly_config=self._anomaly_config,
            race_anomalies=_build_race_anomalies(
                records,
                self._anomaly_config,
            ),
        )
