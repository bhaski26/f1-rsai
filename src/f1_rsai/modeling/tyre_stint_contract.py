from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

from f1_rsai.data.canonical_race import CanonicalRaceLap
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreStintIdentity,
    degradation_fingerprint,
    validate_digest,
    validate_integer,
)

TYRE_STINT_EXTRACTION_VERSION = "1.0.0"


class TyreLapExclusionReason(StrEnum):
    MISSING_STINT = "missing_stint"
    MISSING_STINT_RECORD = "missing_stint_record"
    OUTSIDE_STINT_BOUNDARY = "outside_stint_boundary"
    UNKNOWN_COMPOUND = "unknown_compound"
    INELIGIBLE_COMPOUND = "ineligible_compound"
    COMPOUND_MISMATCH = "compound_mismatch"
    MISSING_TYRE_AGE = "missing_tyre_age"
    MISSING_LAP_TIME = "missing_lap_time"
    MISSING_COMPLETION_TIME = "missing_completion_time"
    DELETED_LAP = "deleted_lap"
    INACCURATE_LAP = "inaccurate_lap"
    INVALID_QUALITY = "invalid_quality"
    PIT_LAP = "pit_lap"
    NON_GREEN_TRACK = "non_green_track"
    UNKNOWN_TRACK_STATUS = "unknown_track_status"
    OPENING_RACE_LAP = "opening_race_lap"
    INVALID_STINT_STRUCTURE = "invalid_stint_structure"
    INSUFFICIENT_STINT_LAPS = "insufficient_stint_laps"


class TyreStintExclusionReason(StrEnum):
    MISSING_LAPS = "missing_laps"
    INVALID_BOUNDARY = "invalid_boundary"
    NONCONSECUTIVE_LAPS = "nonconsecutive_laps"
    INCONSISTENT_COMPOUND = "inconsistent_compound"
    INCONSISTENT_TYRE_AGE = "inconsistent_tyre_age"
    INELIGIBLE_COMPOUND = "ineligible_compound"
    INSUFFICIENT_ELIGIBLE_LAPS = "insufficient_eligible_laps"


@dataclass(frozen=True, slots=True)
class TyreStintExtractionConfig:
    minimum_eligible_laps: int = 5
    include_wet_compounds: bool = False
    require_green_track: bool = True
    exclude_opening_race_lap: bool = True

    def __post_init__(self) -> None:
        validate_integer(
            "minimum_eligible_laps",
            self.minimum_eligible_laps,
            minimum=2,
        )

        for name in (
            "include_wet_compounds",
            "require_green_track",
            "exclude_opening_race_lap",
        ):
            if type(getattr(self, name)) is not bool:
                raise TyreDegradationError(f"{name} must be a boolean.")

    @property
    def eligible_compounds(
        self,
    ) -> frozenset[TyreDegradationCompound]:
        compounds = {
            TyreDegradationCompound.SOFT,
            TyreDegradationCompound.MEDIUM,
            TyreDegradationCompound.HARD,
        }

        if self.include_wet_compounds:
            compounds.update(
                {
                    TyreDegradationCompound.INTERMEDIATE,
                    TyreDegradationCompound.WET,
                }
            )

        return frozenset(compounds)

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_STINT_EXTRACTION_VERSION,
            "minimum_eligible_laps": self.minimum_eligible_laps,
            "include_wet_compounds": self.include_wet_compounds,
            "require_green_track": self.require_green_track,
            "exclude_opening_race_lap": self.exclude_opening_race_lap,
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreStintObservation:
    identity: TyreStintIdentity
    lap: CanonicalRaceLap

    def __post_init__(self) -> None:
        race = self.lap.session.race

        if (
            race.season != self.identity.season
            or race.round_number != self.identity.round_number
            or self.lap.driver_id != self.identity.driver_id
            or self.lap.stint_number != self.identity.stint_number
        ):
            raise TyreDegradationError("Observation identity does not match its canonical lap.")

        if self.lap.tyre_age_laps is None:
            raise TyreDegradationError("Observation requires a known tyre age.")

        if self.lap.lap_time_seconds is None:
            raise TyreDegradationError("Observation requires a lap time.")

        if self.lap.lap_end_seconds is None:
            raise TyreDegradationError("Observation requires a completion time.")

    @property
    def lap_number(self) -> int:
        return self.lap.lap_number

    @property
    def tyre_age_laps(self) -> int:
        value = self.lap.tyre_age_laps

        if value is None:
            raise TyreDegradationError("Missing tyre age.")

        return value

    @property
    def lap_time_seconds(self) -> float:
        value = self.lap.lap_time_seconds

        if value is None:
            raise TyreDegradationError("Missing lap time.")

        return value

    @property
    def completed_at_seconds(self) -> float:
        value = self.lap.lap_end_seconds

        if value is None:
            raise TyreDegradationError("Missing completion time.")

        return value

    @property
    def compound(self) -> TyreDegradationCompound:
        return TyreDegradationCompound(self.lap.compound.value)

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity.payload(),
            "lap": self.lap.model_dump(mode="json"),
        }


@dataclass(frozen=True, slots=True)
class TyreLapExclusion:
    season: int
    round_number: int
    driver_id: str
    lap_number: int
    stint_number: int | None
    reason: TyreLapExclusionReason

    @property
    def lap_key(self) -> tuple[int, int, str, int]:
        return (
            self.season,
            self.round_number,
            self.driver_id,
            self.lap_number,
        )

    def payload(self) -> dict[str, object]:
        return {
            "season": self.season,
            "round_number": self.round_number,
            "driver_id": self.driver_id,
            "lap_number": self.lap_number,
            "stint_number": self.stint_number,
            "reason": self.reason.value,
        }


@dataclass(frozen=True, slots=True)
class TyreStintExclusion:
    identity: TyreStintIdentity
    reason: TyreStintExclusionReason
    observed_laps: int
    eligible_laps: int

    def __post_init__(self) -> None:
        validate_integer(
            "observed_laps",
            self.observed_laps,
        )

        validate_integer(
            "eligible_laps",
            self.eligible_laps,
        )

        if self.eligible_laps > self.observed_laps:
            raise TyreDegradationError("Eligible laps exceed observed laps.")

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity.payload(),
            "reason": self.reason.value,
            "observed_laps": self.observed_laps,
            "eligible_laps": self.eligible_laps,
        }


@dataclass(frozen=True, slots=True)
class ExtractedTyreStint:
    identity: TyreStintIdentity
    compound: TyreDegradationCompound
    first_lap: int
    last_lap: int
    initial_tyre_age_laps: int | None
    final_tyre_age_laps: int | None
    fresh_tyre: bool | None
    observations: tuple[TyreStintObservation, ...]

    def __post_init__(self) -> None:
        validate_integer("first_lap", self.first_lap, minimum=1)
        validate_integer("last_lap", self.last_lap, minimum=1)

        if self.last_lap < self.first_lap:
            raise TyreDegradationError("Invalid stint boundary.")

        if len(self.observations) < 2:
            raise TyreDegradationError("A retained stint requires at least two observations.")

        if self.compound is TyreDegradationCompound.UNKNOWN:
            raise TyreDegradationError("Retained stint cannot have an unknown compound.")

        for observation in self.observations:
            if observation.identity != self.identity:
                raise TyreDegradationError("Observation belongs to another stint.")

            if observation.compound != self.compound:
                raise TyreDegradationError("Observation compound does not match stint.")

            if not self.first_lap <= observation.lap_number <= self.last_lap:
                raise TyreDegradationError("Observation is outside the stint boundary.")

        for previous, current in pairwise(self.observations):
            lap_difference = current.lap_number - previous.lap_number

            age_difference = current.tyre_age_laps - previous.tyre_age_laps

            if lap_difference <= 0:
                raise TyreDegradationError("Observations must be unique and chronological.")

            if age_difference != lap_difference:
                raise TyreDegradationError("Observation tyre ages are inconsistent.")

            if current.completed_at_seconds <= previous.completed_at_seconds:
                raise TyreDegradationError("Observation completion times are not chronological.")

    @property
    def observed_stint_laps(self) -> int:
        return self.last_lap - self.first_lap + 1

    @property
    def eligible_lap_count(self) -> int:
        return len(self.observations)

    @property
    def reference_observation(self) -> TyreStintObservation:
        return self.observations[0]

    @property
    def reference_age_laps(self) -> int:
        return self.reference_observation.tyre_age_laps

    @property
    def maximum_observed_age_laps(self) -> int:
        return self.observations[-1].tyre_age_laps

    @property
    def coverage_fraction(self) -> float:
        return self.eligible_lap_count / self.observed_stint_laps

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity.payload(),
            "compound": self.compound.value,
            "first_lap": self.first_lap,
            "last_lap": self.last_lap,
            "initial_tyre_age_laps": self.initial_tyre_age_laps,
            "final_tyre_age_laps": self.final_tyre_age_laps,
            "fresh_tyre": self.fresh_tyre,
            "observations": [observation.payload() for observation in self.observations],
        }


@dataclass(frozen=True, slots=True)
class TyreStintDataset:
    source_dataset_fingerprint: str
    configuration_fingerprint: str
    source_lap_count: int
    source_stint_count: int
    stints: tuple[ExtractedTyreStint, ...]
    excluded_laps: tuple[TyreLapExclusion, ...]
    excluded_stints: tuple[TyreStintExclusion, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "source_dataset_fingerprint",
            self.source_dataset_fingerprint,
        )

        validate_digest(
            "configuration_fingerprint",
            self.configuration_fingerprint,
        )

        validate_integer(
            "source_lap_count",
            self.source_lap_count,
        )

        validate_integer(
            "source_stint_count",
            self.source_stint_count,
        )

        if self.eligible_lap_count + len(self.excluded_laps) != self.source_lap_count:
            raise TyreDegradationError("Source lap inventory is not fully accounted for.")

        if len(self.stints) + len(self.excluded_stints) != self.source_stint_count:
            raise TyreDegradationError("Source stint inventory is not fully accounted for.")

        stint_keys = [stint.identity.stint_key for stint in self.stints] + [
            stint.identity.stint_key for stint in self.excluded_stints
        ]

        if len(stint_keys) != len(set(stint_keys)):
            raise TyreDegradationError("Duplicate stint identities.")

        lap_keys = [
            (
                observation.identity.season,
                observation.identity.round_number,
                observation.identity.driver_id,
                observation.lap_number,
            )
            for stint in self.stints
            for observation in stint.observations
        ] + [exclusion.lap_key for exclusion in self.excluded_laps]

        if len(lap_keys) != len(set(lap_keys)):
            raise TyreDegradationError("Duplicate lap identities.")

    @property
    def stint_count(self) -> int:
        return len(self.stints)

    @property
    def eligible_lap_count(self) -> int:
        return sum(stint.eligible_lap_count for stint in self.stints)

    @property
    def race_keys(self) -> tuple[tuple[int, int], ...]:
        return tuple(sorted({stint.identity.race_key for stint in self.stints}))

    @property
    def race_count(self) -> int:
        return len(self.race_keys)

    @property
    def coverage_fraction(self) -> float:
        if self.source_lap_count == 0:
            return 0.0

        return self.eligible_lap_count / self.source_lap_count

    def summary(self) -> dict[str, object]:
        lap_reasons: dict[str, int] = {}
        stint_reasons: dict[str, int] = {}
        compound_counts: dict[str, int] = {}

        for exclusion in self.excluded_laps:
            reason = exclusion.reason.value
            lap_reasons[reason] = lap_reasons.get(reason, 0) + 1

        for stint_exclusion in self.excluded_stints:
            reason = stint_exclusion.reason.value
            stint_reasons[reason] = stint_reasons.get(reason, 0) + 1

        for stint in self.stints:
            compound = stint.compound.value
            compound_counts[compound] = compound_counts.get(compound, 0) + 1

        return {
            "source_laps": self.source_lap_count,
            "source_stints": self.source_stint_count,
            "retained_stints": self.stint_count,
            "eligible_laps": self.eligible_lap_count,
            "excluded_laps": len(self.excluded_laps),
            "excluded_stints": len(self.excluded_stints),
            "retained_races": self.race_count,
            "coverage_fraction": self.coverage_fraction,
            "compound_stint_counts": compound_counts,
            "lap_exclusion_reasons": lap_reasons,
            "stint_exclusion_reasons": stint_reasons,
        }

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_STINT_EXTRACTION_VERSION,
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "configuration_fingerprint": (self.configuration_fingerprint),
            "source_lap_count": self.source_lap_count,
            "source_stint_count": self.source_stint_count,
            "stints": [stint.payload() for stint in self.stints],
            "excluded_laps": [exclusion.payload() for exclusion in self.excluded_laps],
            "excluded_stints": [exclusion.payload() for exclusion in self.excluded_stints],
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
