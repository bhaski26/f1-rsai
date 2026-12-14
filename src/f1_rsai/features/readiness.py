from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from enum import StrEnum
from itertools import pairwise
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.features.eligibility import (
    ObservationRejectionReason,
    evaluate_observation,
)

MODELING_READINESS_REPORT_VERSION = "1.0.0"


class ReadinessReportModel(BaseModel):
    """Base model for modeling readiness reports."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


class PairRejectionReason(StrEnum):
    """Reasons why a candidate training pair is ineligible."""

    NON_CONSECUTIVE_LAPS = "NON_CONSECUTIVE_LAPS"

    DUPLICATE_CURRENT_LAP = "DUPLICATE_CURRENT_LAP"
    DUPLICATE_TARGET_LAP = "DUPLICATE_TARGET_LAP"

    MISSING_CURRENT_LAP_TIME = "MISSING_CURRENT_LAP_TIME"
    MISSING_TARGET_LAP_TIME = "MISSING_TARGET_LAP_TIME"

    INVALID_CURRENT_LAP_TIME = "INVALID_CURRENT_LAP_TIME"
    INVALID_TARGET_LAP_TIME = "INVALID_TARGET_LAP_TIME"

    CURRENT_QUALITY_FLAG_NOT_ACCEPTED = "CURRENT_QUALITY_FLAG_NOT_ACCEPTED"

    TARGET_QUALITY_FLAG_NOT_ACCEPTED = "TARGET_QUALITY_FLAG_NOT_ACCEPTED"


class ModelingReadinessConfig(ReadinessReportModel):
    """Configuration for supervised pair eligibility."""

    accepted_quality_flags: tuple[QualityFlag, ...] = (QualityFlag.VALID,)

    @field_validator("accepted_quality_flags")
    @classmethod
    def validate_accepted_quality_flags(
        cls,
        value: tuple[QualityFlag, ...],
    ) -> tuple[QualityFlag, ...]:
        """Require a non-empty set of unique quality flags."""

        if not value:
            raise ValueError("At least one accepted quality flag is required.")

        if len(value) != len(set(value)):
            raise ValueError("Accepted quality flags must be unique.")

        return value


class RaceDriverKey(ReadinessReportModel):
    """Identify one driver within a particular race."""

    season: int = Field(ge=1950)

    round: int = Field(ge=1)

    driver_id: str = Field(min_length=1)


class RejectedLapPair(RaceDriverKey):
    """Describe an ineligible supervised learning pair."""

    current_lap_number: int = Field(ge=1)

    target_lap_number: int = Field(ge=1)

    reasons: tuple[PairRejectionReason, ...] = Field(
        min_length=1,
    )


class PairEligibilitySummary(ReadinessReportModel):
    """Summarize candidate pair eligibility."""

    candidate_pairs: int = Field(ge=0)

    eligible_pairs: int = Field(ge=0)

    rejected_pairs: int = Field(ge=0)

    eligible_pair_percentage: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_pair_counts(self) -> Self:
        """Require internally consistent pair counts and percentages."""

        if self.eligible_pairs + self.rejected_pairs != self.candidate_pairs:
            raise ValueError("Eligible and rejected pairs must sum to candidate pairs.")

        expected_percentage = (
            self.eligible_pairs / self.candidate_pairs * 100.0 if self.candidate_pairs else 0.0
        )

        if not math.isclose(
            self.eligible_pair_percentage,
            expected_percentage,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("Eligible pair percentage does not match pair counts.")

        return self


class DriverReadinessSummary(RaceDriverKey):
    """Summarize supervised learning potential for one driver."""

    total_records: int = Field(ge=1)

    unique_laps: int = Field(ge=1)

    first_lap: int = Field(ge=1)

    last_lap: int = Field(ge=1)

    pair_eligibility: PairEligibilitySummary


class ModelingReadinessReport(ReadinessReportModel):
    """Structured assessment of next-lap training pair eligibility."""

    report_version: str = MODELING_READINESS_REPORT_VERSION

    config: ModelingReadinessConfig

    total_records: int = Field(ge=0)

    unique_races: int = Field(ge=0)

    race_driver_groups: int = Field(ge=0)

    unique_lap_keys: int = Field(ge=0)

    excess_duplicate_records: int = Field(ge=0)

    terminal_lap_keys: int = Field(ge=0)

    pair_eligibility: PairEligibilitySummary

    rejection_reason_counts: dict[PairRejectionReason, int]

    driver_readiness: tuple[DriverReadinessSummary, ...]

    rejected_pairs: tuple[RejectedLapPair, ...]


def _build_pair_eligibility_summary(
    candidate_pairs: int,
    eligible_pairs: int,
) -> PairEligibilitySummary:
    """Construct an internally consistent pair eligibility summary."""

    rejected_pairs = candidate_pairs - eligible_pairs

    eligible_pair_percentage = eligible_pairs / candidate_pairs * 100.0 if candidate_pairs else 0.0

    return PairEligibilitySummary(
        candidate_pairs=candidate_pairs,
        eligible_pairs=eligible_pairs,
        rejected_pairs=rejected_pairs,
        eligible_pair_percentage=eligible_pair_percentage,
    )


def _group_records(
    records: Sequence[CanonicalLapRecord],
) -> dict[
    tuple[int, int, str],
    dict[int, list[CanonicalLapRecord]],
]:
    """Group canonical records by race, driver, and lap number."""

    grouped_records: dict[
        tuple[int, int, str],
        dict[int, list[CanonicalLapRecord]],
    ] = {}

    for record in records:
        group_key = (
            record.season,
            record.round,
            record.driver_id,
        )

        driver_laps = grouped_records.setdefault(
            group_key,
            defaultdict(list),
        )

        driver_laps[record.lap_number].append(record)

    return grouped_records


_CURRENT_REJECTION_MAPPING = {
    ObservationRejectionReason.MISSING_LAP_TIME: (PairRejectionReason.MISSING_CURRENT_LAP_TIME),
    ObservationRejectionReason.INVALID_LAP_TIME: (PairRejectionReason.INVALID_CURRENT_LAP_TIME),
    ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED: (
        PairRejectionReason.CURRENT_QUALITY_FLAG_NOT_ACCEPTED
    ),
}


_TARGET_REJECTION_MAPPING = {
    ObservationRejectionReason.MISSING_LAP_TIME: (PairRejectionReason.MISSING_TARGET_LAP_TIME),
    ObservationRejectionReason.INVALID_LAP_TIME: (PairRejectionReason.INVALID_TARGET_LAP_TIME),
    ObservationRejectionReason.QUALITY_FLAG_NOT_ACCEPTED: (
        PairRejectionReason.TARGET_QUALITY_FLAG_NOT_ACCEPTED
    ),
}


def _evaluate_candidate_pair(
    current_lap_number: int,
    target_lap_number: int,
    current_records: Sequence[CanonicalLapRecord],
    target_records: Sequence[CanonicalLapRecord],
    config: ModelingReadinessConfig,
) -> tuple[PairRejectionReason, ...]:
    """Evaluate structural eligibility using shared observation rules."""

    reasons: list[PairRejectionReason] = []

    if target_lap_number != current_lap_number + 1:
        reasons.append(PairRejectionReason.NON_CONSECUTIVE_LAPS)

    current_reasons = evaluate_observation(
        records=current_records,
        accepted_quality_flags=config.accepted_quality_flags,
    )

    target_reasons = evaluate_observation(
        records=target_records,
        accepted_quality_flags=config.accepted_quality_flags,
    )

    if ObservationRejectionReason.DUPLICATE_LAP in current_reasons:
        reasons.append(PairRejectionReason.DUPLICATE_CURRENT_LAP)

    if ObservationRejectionReason.DUPLICATE_LAP in target_reasons:
        reasons.append(PairRejectionReason.DUPLICATE_TARGET_LAP)

    for reason in current_reasons:
        if reason != ObservationRejectionReason.DUPLICATE_LAP:
            reasons.append(_CURRENT_REJECTION_MAPPING[reason])

    for reason in target_reasons:
        if reason != ObservationRejectionReason.DUPLICATE_LAP:
            reasons.append(_TARGET_REJECTION_MAPPING[reason])

    return tuple(reasons)


class ModelingReadinessAnalyzer:
    """Assess structural readiness for next-lap prediction."""

    def __init__(
        self,
        config: ModelingReadinessConfig | None = None,
    ) -> None:
        self._config = config if config is not None else ModelingReadinessConfig()

    def analyze(
        self,
        records: Sequence[CanonicalLapRecord],
    ) -> ModelingReadinessReport:
        """Generate a deterministic modeling readiness report."""

        grouped_records = _group_records(records)

        unique_races = {(record.season, record.round) for record in records}

        driver_summaries: list[DriverReadinessSummary] = []

        rejected_pairs: list[RejectedLapPair] = []

        rejection_reason_counts: Counter[PairRejectionReason] = Counter()

        total_candidate_pairs = 0
        total_eligible_pairs = 0
        total_unique_lap_keys = 0
        total_terminal_lap_keys = 0

        for group_key in sorted(grouped_records):
            season, race_round, driver_id = group_key

            lap_records = grouped_records[group_key]

            lap_numbers = sorted(lap_records)

            unique_laps = len(lap_numbers)

            total_unique_lap_keys += unique_laps

            total_terminal_lap_keys += 1

            driver_total_records = sum(len(observations) for observations in lap_records.values())

            driver_candidate_pairs = max(
                0,
                unique_laps - 1,
            )

            driver_eligible_pairs = 0

            for current_lap, target_lap in pairwise(lap_numbers):
                reasons = _evaluate_candidate_pair(
                    current_lap_number=current_lap,
                    target_lap_number=target_lap,
                    current_records=lap_records[current_lap],
                    target_records=lap_records[target_lap],
                    config=self._config,
                )

                if not reasons:
                    driver_eligible_pairs += 1
                    continue

                rejection_reason_counts.update(reasons)

                rejected_pairs.append(
                    RejectedLapPair(
                        season=season,
                        round=race_round,
                        driver_id=driver_id,
                        current_lap_number=current_lap,
                        target_lap_number=target_lap,
                        reasons=reasons,
                    )
                )

            total_candidate_pairs += driver_candidate_pairs

            total_eligible_pairs += driver_eligible_pairs

            driver_summaries.append(
                DriverReadinessSummary(
                    season=season,
                    round=race_round,
                    driver_id=driver_id,
                    total_records=driver_total_records,
                    unique_laps=unique_laps,
                    first_lap=lap_numbers[0],
                    last_lap=lap_numbers[-1],
                    pair_eligibility=(
                        _build_pair_eligibility_summary(
                            candidate_pairs=driver_candidate_pairs,
                            eligible_pairs=driver_eligible_pairs,
                        )
                    ),
                )
            )

        return ModelingReadinessReport(
            config=self._config,
            total_records=len(records),
            unique_races=len(unique_races),
            race_driver_groups=len(grouped_records),
            unique_lap_keys=total_unique_lap_keys,
            excess_duplicate_records=(len(records) - total_unique_lap_keys),
            terminal_lap_keys=total_terminal_lap_keys,
            pair_eligibility=_build_pair_eligibility_summary(
                candidate_pairs=total_candidate_pairs,
                eligible_pairs=total_eligible_pairs,
            ),
            rejection_reason_counts={
                reason: rejection_reason_counts[reason] for reason in PairRejectionReason
            },
            driver_readiness=tuple(driver_summaries),
            rejected_pairs=tuple(rejected_pairs),
        )
