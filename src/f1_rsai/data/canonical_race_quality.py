from __future__ import annotations

from collections import Counter, defaultdict
from enum import StrEnum
from itertools import pairwise

from pydantic import Field

from f1_rsai.data.canonical_race import (
    CanonicalRaceLap,
    CanonicalRaceModel,
    RaceDataQuality,
    TyreCompound,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalRaceDataset,
)


class QualitySeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class CanonicalQualityIssue(CanonicalRaceModel):
    code: str
    severity: QualitySeverity
    message: str
    affected_records: int = Field(ge=1)


class CanonicalQualityReport(CanonicalRaceModel):
    session_key: str
    total_laps: int = Field(ge=0)
    observed_drivers: int = Field(ge=0)
    valid_lap_times: int = Field(ge=0)
    missing_lap_times: int = Field(ge=0)
    suspect_laps: int = Field(ge=0)
    deleted_laps: int = Field(ge=0)
    inaccurate_laps: int = Field(ge=0)
    unknown_compounds: int = Field(ge=0)
    missing_tyre_ages: int = Field(ge=0)
    missing_positions: int = Field(ge=0)
    missing_lap_boundaries: int = Field(ge=0)
    internal_lap_gaps: int = Field(ge=0)
    consecutive_timed_pairs: int = Field(ge=0)
    clean_timed_pairs: int = Field(ge=0)
    incomplete_pit_stops: int = Field(ge=0)
    conflicting_stints: int = Field(ge=0)
    issues: tuple[CanonicalQualityIssue, ...] = ()

    @property
    def error_count(self) -> int:
        return sum(issue.severity is QualitySeverity.ERROR for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity is QualitySeverity.WARNING for issue in self.issues)

    @property
    def structurally_valid(self) -> bool:
        return self.error_count == 0

    @property
    def lap_time_coverage(self) -> float:
        if self.total_laps == 0:
            return 0.0

        return self.valid_lap_times / self.total_laps

    @property
    def has_pace_candidates(self) -> bool:
        return self.structurally_valid and self.clean_timed_pairs > 0

    def summary(self) -> dict[str, object]:
        return {
            **self.model_dump(mode="json"),
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "structurally_valid": self.structurally_valid,
            "lap_time_coverage": self.lap_time_coverage,
            "has_pace_candidates": self.has_pace_candidates,
        }


def is_clean_timed_lap(
    lap: CanonicalRaceLap,
) -> bool:
    return (
        lap.lap_time_seconds is not None
        and lap.is_deleted is not True
        and lap.is_accurate is True
        and lap.quality_flag is RaceDataQuality.VALID
        and not lap.is_pit_lap
    )


class CanonicalRaceQualityValidator:
    """Assess canonical data without modifying source records."""

    def validate(
        self,
        dataset: CanonicalRaceDataset,
    ) -> CanonicalQualityReport:
        issues: list[CanonicalQualityIssue] = []

        def add_issue(
            code: str,
            severity: QualitySeverity,
            message: str,
            count: int,
        ) -> None:
            if count > 0:
                issues.append(
                    CanonicalQualityIssue(
                        code=code,
                        severity=severity,
                        message=message,
                        affected_records=count,
                    )
                )

        laps = dataset.laps

        missing_lap_times = sum(lap.lap_time_seconds is None for lap in laps)

        suspect_laps = sum(
            lap.quality_flag
            in {
                RaceDataQuality.SUSPECT,
                RaceDataQuality.CONFLICTING,
            }
            for lap in laps
        )

        deleted_laps = sum(lap.is_deleted is True for lap in laps)

        inaccurate_laps = sum(lap.is_accurate is False for lap in laps)

        unknown_compounds = sum(lap.compound is TyreCompound.UNKNOWN for lap in laps)

        missing_tyre_ages = sum(lap.tyre_age_laps is None for lap in laps)

        missing_positions = sum(lap.position is None for lap in laps)

        missing_lap_boundaries = sum(
            lap.lap_start_seconds is None or lap.lap_end_seconds is None for lap in laps
        )

        incomplete_pit_stops = sum(stop.pit_out_seconds is None for stop in dataset.pit_stops)

        conflicting_stints = sum(
            stint.quality_flag is RaceDataQuality.CONFLICTING for stint in dataset.tyre_stints
        )

        driver_inventory = {driver.driver_id for driver in dataset.drivers}

        observed_drivers = {lap.driver_id for lap in laps}

        unknown_driver_laps = sum(lap.driver_id not in driver_inventory for lap in laps)

        unknown_results = sum(
            result.driver_id not in driver_inventory for result in dataset.results
        )

        unknown_stints = sum(
            stint.driver_id not in driver_inventory for stint in dataset.tyre_stints
        )

        unknown_stops = sum(stop.driver_id not in driver_inventory for stop in dataset.pit_stops)

        source_ids = Counter(
            (
                record.provenance.source,
                record.provenance.source_record_id,
            )
            for record in dataset.records
        )

        duplicate_source_ids = sum(count - 1 for count in source_ids.values() if count > 1)

        groups: dict[
            str,
            list[CanonicalRaceLap],
        ] = defaultdict(list)

        for lap in laps:
            groups[lap.driver_id].append(lap)

        internal_lap_gaps = 0
        consecutive_timed_pairs = 0
        clean_timed_pairs = 0
        nonmonotonic_boundaries = 0

        for group in groups.values():
            ordered = sorted(
                group,
                key=lambda lap: lap.lap_number,
            )

            for previous, current in pairwise(ordered):
                difference = current.lap_number - previous.lap_number

                if difference > 1:
                    internal_lap_gaps += difference - 1

                if (
                    previous.lap_end_seconds is not None
                    and current.lap_end_seconds is not None
                    and current.lap_end_seconds <= previous.lap_end_seconds
                ):
                    nonmonotonic_boundaries += 1

                if difference != 1:
                    continue

                if previous.lap_time_seconds is not None and current.lap_time_seconds is not None:
                    consecutive_timed_pairs += 1

                if is_clean_timed_lap(previous) and is_clean_timed_lap(current):
                    clean_timed_pairs += 1

        add_issue(
            "EMPTY_LAPS",
            QualitySeverity.ERROR,
            "Dataset contains no lap records.",
            int(not laps),
        )

        add_issue(
            "UNKNOWN_DRIVER_LAPS",
            QualitySeverity.ERROR,
            "Lap records reference unknown drivers.",
            unknown_driver_laps,
        )

        add_issue(
            "UNKNOWN_RESULT_DRIVERS",
            QualitySeverity.ERROR,
            "Results reference unknown drivers.",
            unknown_results,
        )

        add_issue(
            "UNKNOWN_STINT_DRIVERS",
            QualitySeverity.ERROR,
            "Tyre stints reference unknown drivers.",
            unknown_stints,
        )

        add_issue(
            "UNKNOWN_PIT_STOP_DRIVERS",
            QualitySeverity.ERROR,
            "Pit stops reference unknown drivers.",
            unknown_stops,
        )

        add_issue(
            "DUPLICATE_SOURCE_IDS",
            QualitySeverity.ERROR,
            "Source record identifiers are duplicated.",
            duplicate_source_ids,
        )

        add_issue(
            "NONMONOTONIC_LAP_BOUNDARIES",
            QualitySeverity.ERROR,
            "Driver lap completion times are not increasing.",
            nonmonotonic_boundaries,
        )

        add_issue(
            "MISSING_LAP_TIMES",
            QualitySeverity.WARNING,
            "Lap timing values are unavailable.",
            missing_lap_times,
        )

        add_issue(
            "SUSPECT_LAPS",
            QualitySeverity.WARNING,
            "Lap records contain suspect quality flags.",
            suspect_laps,
        )

        add_issue(
            "DELETED_LAPS",
            QualitySeverity.INFO,
            "Provider-deleted laps are preserved.",
            deleted_laps,
        )

        add_issue(
            "INACCURATE_LAPS",
            QualitySeverity.WARNING,
            "Provider marked lap timing as inaccurate.",
            inaccurate_laps,
        )

        add_issue(
            "UNKNOWN_COMPOUNDS",
            QualitySeverity.WARNING,
            "Tyre compounds are unknown.",
            unknown_compounds,
        )

        add_issue(
            "MISSING_TYRE_AGES",
            QualitySeverity.WARNING,
            "Tyre age values are unavailable.",
            missing_tyre_ages,
        )

        add_issue(
            "MISSING_POSITIONS",
            QualitySeverity.WARNING,
            "Lap positions are unavailable.",
            missing_positions,
        )

        add_issue(
            "MISSING_LAP_BOUNDARIES",
            QualitySeverity.WARNING,
            "Lap start or completion timestamps are unavailable.",
            missing_lap_boundaries,
        )

        add_issue(
            "INTERNAL_LAP_GAPS",
            QualitySeverity.WARNING,
            "Driver lap sequences contain internal gaps.",
            internal_lap_gaps,
        )

        add_issue(
            "INCOMPLETE_PIT_STOPS",
            QualitySeverity.WARNING,
            "Reconstructed pit entries have no matched exit.",
            incomplete_pit_stops,
        )

        add_issue(
            "CONFLICTING_STINTS",
            QualitySeverity.WARNING,
            "Derived tyre stints contain conflicting observations.",
            conflicting_stints,
        )

        add_issue(
            "MISSING_WEATHER",
            QualitySeverity.WARNING,
            "No weather observations are available.",
            int(not dataset.weather),
        )

        add_issue(
            "MISSING_RACE_CONTROL",
            QualitySeverity.WARNING,
            "No race control observations are available.",
            int(not dataset.race_control_events),
        )

        add_issue(
            "MISSING_RESULTS",
            QualitySeverity.WARNING,
            "No race results are available.",
            int(not dataset.results),
        )

        add_issue(
            "NO_CLEAN_TIMED_PAIRS",
            QualitySeverity.WARNING,
            "No consecutive clean timed lap candidates exist.",
            int(clean_timed_pairs == 0),
        )

        return CanonicalQualityReport(
            session_key=dataset.session.session_key,
            total_laps=len(laps),
            observed_drivers=len(observed_drivers),
            valid_lap_times=len(laps) - missing_lap_times,
            missing_lap_times=missing_lap_times,
            suspect_laps=suspect_laps,
            deleted_laps=deleted_laps,
            inaccurate_laps=inaccurate_laps,
            unknown_compounds=unknown_compounds,
            missing_tyre_ages=missing_tyre_ages,
            missing_positions=missing_positions,
            missing_lap_boundaries=missing_lap_boundaries,
            internal_lap_gaps=internal_lap_gaps,
            consecutive_timed_pairs=consecutive_timed_pairs,
            clean_timed_pairs=clean_timed_pairs,
            incomplete_pit_stops=incomplete_pit_stops,
            conflicting_stints=conflicting_stints,
            issues=tuple(issues),
        )
