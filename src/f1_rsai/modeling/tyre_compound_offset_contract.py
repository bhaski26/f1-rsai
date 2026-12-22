"""Evidence contracts for relative compound pace offsets."""

from dataclasses import dataclass
from enum import StrEnum

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_COMPOUND_OFFSET_SCHEMA_VERSION = 1


class TyreCompoundOffsetStatus(StrEnum):
    ESTIMATED = "estimated"
    REFERENCE = "reference"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class TyreCompoundOffsetConfig:
    reference_compound: TyreDegradationCompound = TyreDegradationCompound.HARD

    reference_age_laps: int = 5
    maximum_race_lap_distance: int = 30

    minimum_matched_races: int = 3
    minimum_matched_drivers: int = 3
    minimum_matched_pairs: int = 10

    maximum_absolute_offset_seconds: float = 5.0

    def __post_init__(self) -> None:
        if self.reference_compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Reference compound must be dry.")

        for name, value in (
            ("reference_age_laps", self.reference_age_laps),
            (
                "maximum_race_lap_distance",
                self.maximum_race_lap_distance,
            ),
            ("minimum_matched_races", self.minimum_matched_races),
            ("minimum_matched_drivers", self.minimum_matched_drivers),
            ("minimum_matched_pairs", self.minimum_matched_pairs),
        ):
            validate_integer(name, value, minimum=1)

        validate_finite_number(
            "maximum_absolute_offset_seconds",
            self.maximum_absolute_offset_seconds,
            minimum=0.001,
        )

    def payload(self) -> dict[str, object]:
        return {
            "reference_compound": self.reference_compound.value,
            "reference_age_laps": self.reference_age_laps,
            "maximum_race_lap_distance": self.maximum_race_lap_distance,
            "minimum_matched_races": self.minimum_matched_races,
            "minimum_matched_drivers": self.minimum_matched_drivers,
            "minimum_matched_pairs": self.minimum_matched_pairs,
            "maximum_absolute_offset_seconds": (self.maximum_absolute_offset_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreCompoundOffsetEstimate:
    compound: TyreDegradationCompound
    status: TyreCompoundOffsetStatus

    offset_seconds: float | None

    matched_races: int
    matched_drivers: int
    matched_pairs: int

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported compound.")

        if not isinstance(self.status, TyreCompoundOffsetStatus):
            raise TyreDegradationError("Invalid offset status.")

        for name, value in (
            ("matched_races", self.matched_races),
            ("matched_drivers", self.matched_drivers),
            ("matched_pairs", self.matched_pairs),
        ):
            validate_integer(name, value)

        if self.matched_races > self.matched_pairs or self.matched_drivers > self.matched_pairs:
            raise TyreDegradationError("Inconsistent matched evidence counts.")

        if self.status == TyreCompoundOffsetStatus.INSUFFICIENT_EVIDENCE:
            if self.offset_seconds is not None:
                raise TyreDegradationError("Unsupported offset must be unavailable.")

        else:
            if self.offset_seconds is None:
                raise TyreDegradationError("Offset is required.")

            validate_finite_number(
                "offset_seconds",
                self.offset_seconds,
            )

        if self.status == TyreCompoundOffsetStatus.REFERENCE and (
            self.offset_seconds != 0.0 or self.matched_pairs != 0
        ):
            raise TyreDegradationError("Reference offset must be zero without matched pairs.")

        if self.status == TyreCompoundOffsetStatus.ESTIMATED and (
            self.matched_races == 0 or self.matched_drivers == 0 or self.matched_pairs == 0
        ):
            raise TyreDegradationError("Estimated offset requires matched evidence.")

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "status": self.status.value,
            "offset_seconds": self.offset_seconds,
            "matched_races": self.matched_races,
            "matched_drivers": self.matched_drivers,
            "matched_pairs": self.matched_pairs,
        }


@dataclass(frozen=True, slots=True)
class TyreCompoundOffsetResult:
    configuration: TyreCompoundOffsetConfig

    adjusted_dataset_fingerprint: str
    context_configuration_fingerprint: str

    estimates: tuple[TyreCompoundOffsetEstimate, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "adjusted_dataset_fingerprint",
            self.adjusted_dataset_fingerprint,
        )

        validate_digest(
            "context_configuration_fingerprint",
            self.context_configuration_fingerprint,
        )

        expected = tuple(
            sorted(
                DRY_TYRE_COMPOUNDS,
                key=lambda compound: compound.value,
            )
        )

        actual = tuple(estimate.compound for estimate in self.estimates)

        if actual != expected:
            raise TyreDegradationError("Incomplete or unordered compound offset inventory.")

        config = self.configuration

        for estimate in self.estimates:
            is_reference = estimate.compound == config.reference_compound

            if is_reference != (estimate.status == TyreCompoundOffsetStatus.REFERENCE):
                raise TyreDegradationError("Reference compound mismatch.")

            if estimate.status == TyreCompoundOffsetStatus.ESTIMATED:
                if (
                    estimate.matched_races < config.minimum_matched_races
                    or estimate.matched_drivers < config.minimum_matched_drivers
                    or estimate.matched_pairs < config.minimum_matched_pairs
                ):
                    raise TyreDegradationError("Insufficient evidence for estimated offset.")

                offset = estimate.offset_seconds

                if offset is None or abs(offset) > config.maximum_absolute_offset_seconds:
                    raise TyreDegradationError("Estimated offset exceeds configured bounds.")

    def estimate_for(
        self,
        compound: TyreDegradationCompound,
    ) -> TyreCompoundOffsetEstimate:
        for estimate in self.estimates:
            if estimate.compound == compound:
                return estimate

        raise TyreDegradationError(f"No compound offset entry for {compound}.")

    def difference(
        self,
        baseline: TyreDegradationCompound,
        scenario: TyreDegradationCompound,
    ) -> float:
        baseline_estimate = self.estimate_for(baseline)
        scenario_estimate = self.estimate_for(scenario)

        if baseline == scenario:
            return 0.0

        baseline_offset = baseline_estimate.offset_seconds
        scenario_offset = scenario_estimate.offset_seconds

        if baseline_offset is None or scenario_offset is None:
            raise TyreDegradationError("Cross-compound offset evidence is insufficient.")

        return scenario_offset - baseline_offset

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": TYRE_COMPOUND_OFFSET_SCHEMA_VERSION,
            "configuration": self.configuration.payload(),
            "adjusted_dataset_fingerprint": (self.adjusted_dataset_fingerprint),
            "context_configuration_fingerprint": (self.context_configuration_fingerprint),
            "estimates": [estimate.payload() for estimate in self.estimates],
            "training_only": True,
            "causal_compound_effect_established": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
