from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TyrePaceObservation,
)

TYRE_CONTEXT_VERSION = "1.0.0"


class TyreContextEvidence(StrEnum):
    ASSUMED = "assumed"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class TyreContextConfig:
    fuel_burn_kg_per_lap: float = 1.8
    fuel_sensitivity_seconds_per_kg: float = 0.035

    track_evolution_seconds_per_lap: float = 0.0

    enable_fuel_adjustment: bool = True
    enable_track_adjustment: bool = False

    maximum_absolute_adjustment_seconds: float = 15.0

    def __post_init__(self) -> None:
        validate_finite_number(
            "fuel_burn_kg_per_lap",
            self.fuel_burn_kg_per_lap,
            minimum=0.0,
        )

        validate_finite_number(
            "fuel_sensitivity_seconds_per_kg",
            self.fuel_sensitivity_seconds_per_kg,
            minimum=0.0,
        )

        validate_finite_number(
            "track_evolution_seconds_per_lap",
            self.track_evolution_seconds_per_lap,
        )

        validate_finite_number(
            "maximum_absolute_adjustment_seconds",
            self.maximum_absolute_adjustment_seconds,
        )

        if self.maximum_absolute_adjustment_seconds <= 0:
            raise TyreDegradationError("Maximum adjustment must be positive.")

        for name in (
            "enable_fuel_adjustment",
            "enable_track_adjustment",
        ):
            if type(getattr(self, name)) is not bool:
                raise TyreDegradationError(f"{name} must be boolean.")

    @property
    def fuel_effect_seconds_per_lap(self) -> float:
        if not self.enable_fuel_adjustment:
            return 0.0

        value = self.fuel_burn_kg_per_lap * self.fuel_sensitivity_seconds_per_kg

        validate_finite_number(
            "fuel_effect_seconds_per_lap",
            value,
            minimum=0.0,
        )

        return value

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_CONTEXT_VERSION,
            "fuel_burn_kg_per_lap": self.fuel_burn_kg_per_lap,
            "fuel_sensitivity_seconds_per_kg": (self.fuel_sensitivity_seconds_per_kg),
            "track_evolution_seconds_per_lap": (self.track_evolution_seconds_per_lap),
            "enable_fuel_adjustment": (self.enable_fuel_adjustment),
            "enable_track_adjustment": (self.enable_track_adjustment),
            "maximum_absolute_adjustment_seconds": (self.maximum_absolute_adjustment_seconds),
            "empirically_calibrated": False,
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreContextComponents:
    fuel_change_seconds: float
    track_change_seconds: float

    fuel_evidence: TyreContextEvidence
    track_evidence: TyreContextEvidence

    weather_change_seconds: float | None = None
    traffic_change_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "fuel_change_seconds",
            "track_change_seconds",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
            )

        for name in (
            "fuel_evidence",
            "track_evidence",
        ):
            if not isinstance(
                getattr(self, name),
                TyreContextEvidence,
            ):
                raise TyreDegradationError(f"{name} is invalid.")

        if (
            self.fuel_evidence is TyreContextEvidence.UNAVAILABLE
            and self.fuel_change_seconds != 0.0
        ):
            raise TyreDegradationError("Unavailable fuel effect must be zero.")

        if (
            self.track_evidence is TyreContextEvidence.UNAVAILABLE
            and self.track_change_seconds != 0.0
        ):
            raise TyreDegradationError("Unavailable track effect must be zero.")

        if self.weather_change_seconds is not None:
            raise TyreDegradationError("Weather correction is not calibrated.")

        if self.traffic_change_seconds is not None:
            raise TyreDegradationError("Traffic correction is not calibrated.")

        validate_finite_number(
            "total_context_change_seconds",
            self.total_context_change_seconds,
        )

    @property
    def total_context_change_seconds(self) -> float:
        return self.fuel_change_seconds + self.track_change_seconds

    @property
    def complete_context(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "fuel_change_seconds": self.fuel_change_seconds,
            "track_change_seconds": self.track_change_seconds,
            "weather_change_seconds": self.weather_change_seconds,
            "traffic_change_seconds": self.traffic_change_seconds,
            "fuel_evidence": self.fuel_evidence.value,
            "track_evidence": self.track_evidence.value,
            "total_context_change_seconds": (self.total_context_change_seconds),
            "complete_context": self.complete_context,
        }


@dataclass(frozen=True, slots=True)
class AdjustedTyreObservation:
    observation: TyrePaceObservation
    context: TyreContextComponents
    configuration_fingerprint: str

    def __post_init__(self) -> None:
        validate_digest(
            "configuration_fingerprint",
            self.configuration_fingerprint,
        )

        validate_finite_number(
            "adjusted_pace_change_seconds",
            self.adjusted_pace_change_seconds,
        )

        if self.observation.age_since_reference == 0 and (
            self.context.fuel_change_seconds != 0.0 or self.context.track_change_seconds != 0.0
        ):
            raise TyreDegradationError("Reference context adjustment must be zero.")

    @property
    def row_key(self) -> tuple[int, int, str, int, int]:
        return self.observation.row_key

    @property
    def observed_pace_change_seconds(self) -> float:
        return self.observation.observed_pace_change_seconds

    @property
    def adjusted_pace_change_seconds(self) -> float:
        return self.observed_pace_change_seconds - self.context.total_context_change_seconds

    def payload(self) -> dict[str, object]:
        return {
            "observation": self.observation.payload(),
            "context": self.context.payload(),
            "configuration_fingerprint": (self.configuration_fingerprint),
            "observed_pace_change_seconds": (self.observed_pace_change_seconds),
            "adjusted_pace_change_seconds": (self.adjusted_pace_change_seconds),
            "physical_tyre_wear_measured": False,
        }


@dataclass(frozen=True, slots=True)
class AdjustedTyreDataset:
    source_dataset_fingerprint: str
    feature_dataset_fingerprint: str
    extraction_fingerprint: str
    configuration_fingerprint: str

    observations: tuple[AdjustedTyreObservation, ...]

    def __post_init__(self) -> None:
        for name in (
            "source_dataset_fingerprint",
            "feature_dataset_fingerprint",
            "extraction_fingerprint",
            "configuration_fingerprint",
        ):
            validate_digest(
                name,
                getattr(self, name),
            )

        keys = tuple(row.row_key for row in self.observations)

        if len(keys) != len(set(keys)):
            raise TyreDegradationError("Duplicate adjusted observation identity.")

        if keys != tuple(sorted(keys)):
            raise TyreDegradationError("Adjusted observations must be ordered.")

        references = {
            row.observation.identity.stint_key: row
            for row in self.observations
            if row.observation.age_since_reference == 0
        }

        for row in self.observations:
            if row.configuration_fingerprint != self.configuration_fingerprint:
                raise TyreDegradationError("Observation adjustment configuration differs.")

            observation = row.observation

            reference = references.get(observation.identity.stint_key)

            if reference is None:
                raise TyreDegradationError("Adjusted stint has no reference observation.")

            original = reference.observation

            if (
                observation.reference_race_lap != original.race_lap
                or observation.reference_age_laps != original.tyre_age_laps
                or observation.reference_lap_time_seconds != original.lap_time_seconds
                or observation.reference_completed_at_seconds != original.completed_at_seconds
                or observation.compound != original.compound
            ):
                raise TyreDegradationError("Adjusted stint reference is inconsistent.")

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def stint_count(self) -> int:
        return len({row.observation.identity.stint_key for row in self.observations})

    @property
    def race_count(self) -> int:
        return len({row.observation.identity.race_key for row in self.observations})

    def summary(self) -> dict[str, object]:
        return {
            "observations": self.observation_count,
            "stints": self.stint_count,
            "races": self.race_count,
            "negative_observed_changes": sum(
                row.observed_pace_change_seconds < 0 for row in self.observations
            ),
            "negative_adjusted_changes": sum(
                row.adjusted_pace_change_seconds < 0 for row in self.observations
            ),
            "positive_adjusted_changes": sum(
                row.adjusted_pace_change_seconds > 0 for row in self.observations
            ),
            "zero_adjusted_changes": sum(
                row.adjusted_pace_change_seconds == 0 for row in self.observations
            ),
            "weather_adjusted": False,
            "traffic_adjusted": False,
            "empirically_calibrated": False,
        }

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_CONTEXT_VERSION,
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "feature_dataset_fingerprint": (self.feature_dataset_fingerprint),
            "extraction_fingerprint": (self.extraction_fingerprint),
            "configuration_fingerprint": (self.configuration_fingerprint),
            "observations": [row.payload() for row in self.observations],
            "deployment_authorized": False,
        }

    @property
    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
