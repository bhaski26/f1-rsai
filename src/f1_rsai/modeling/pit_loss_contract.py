"""Validated contracts for pit-lane time-loss modeling."""

from dataclasses import dataclass
from enum import Enum

from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyError,
    PitTrackCondition,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

PIT_LOSS_VERSION = "1.0.0"

SUPPORTED_PIT_CONDITIONS = (
    PitTrackCondition.GREEN,
    PitTrackCondition.YELLOW,
    PitTrackCondition.SAFETY_CAR,
    PitTrackCondition.VIRTUAL_SAFETY_CAR,
)


class PitLossError(PitStrategyError):
    """Invalid or unsupported pit-loss calculation."""


class PitLossEvidence(str, Enum):
    """Evidence classification for pit-loss estimates."""

    ASSUMED = "assumed"
    SYNTHETIC = "synthetic"
    HISTORICAL_EXPLORATORY = "historical_exploratory"


def validate_pit_condition(
    condition: PitTrackCondition,
) -> None:
    if not isinstance(condition, PitTrackCondition):
        raise PitLossError("Invalid track condition.")

    if condition not in SUPPORTED_PIT_CONDITIONS:
        raise PitLossError("Unsupported pit-loss track condition.")


@dataclass(frozen=True, slots=True)
class PitLossComponents:
    """Pit-lane traversal and equivalent on-track traversal times."""

    transit_seconds: float
    stationary_seconds: float
    delay_seconds: float
    reference_seconds: float

    def __post_init__(self) -> None:
        validate_finite_number(
            "transit_seconds",
            self.transit_seconds,
            minimum=0.0,
        )
        validate_finite_number(
            "stationary_seconds",
            self.stationary_seconds,
            minimum=0.0,
        )
        validate_finite_number(
            "delay_seconds",
            self.delay_seconds,
            minimum=0.0,
        )
        validate_finite_number(
            "reference_seconds",
            self.reference_seconds,
            minimum=0.0,
        )

        if self.transit_seconds <= 0.0:
            raise PitLossError("Pit transit time must be positive.")

        if self.reference_seconds <= 0.0:
            raise PitLossError("Reference traversal time must be positive.")

        validate_finite_number(
            "gross_seconds",
            self.gross_seconds,
        )
        validate_finite_number(
            "net_loss_seconds",
            self.net_loss_seconds,
        )

    @property
    def gross_seconds(self) -> float:
        return self.transit_seconds + self.stationary_seconds + self.delay_seconds

    @property
    def net_loss_seconds(self) -> float:
        return self.gross_seconds - self.reference_seconds

    def payload(self) -> dict[str, object]:
        return {
            "transit_seconds": self.transit_seconds,
            "stationary_seconds": self.stationary_seconds,
            "delay_seconds": self.delay_seconds,
            "reference_seconds": self.reference_seconds,
            "gross_seconds": self.gross_seconds,
            "net_loss_seconds": self.net_loss_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitLossConditionProfile:
    """Circuit-specific pit-loss assumptions for one track condition."""

    condition: PitTrackCondition
    components: PitLossComponents
    uncertainty_radius_seconds: float

    def __post_init__(self) -> None:
        validate_pit_condition(self.condition)

        if not isinstance(self.components, PitLossComponents):
            raise PitLossError("Invalid pit-loss components.")

        validate_finite_number(
            "uncertainty_radius_seconds",
            self.uncertainty_radius_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "condition": self.condition.value,
            "components": self.components.payload(),
            "uncertainty_radius_seconds": (self.uncertainty_radius_seconds),
        }


@dataclass(frozen=True, slots=True)
class PitLossCircuitProfile:
    """Explicit pit-loss configuration for one circuit."""

    circuit_id: str
    profiles: tuple[PitLossConditionProfile, ...]
    evidence: PitLossEvidence = PitLossEvidence.ASSUMED
    source_fingerprint: str | None = None

    def __post_init__(self) -> None:
        validate_identifier("circuit_id", self.circuit_id)

        if not isinstance(self.profiles, tuple):
            raise PitLossError("Condition profiles must be a tuple.")

        if not self.profiles:
            raise PitLossError("At least one condition profile is required.")

        if not isinstance(self.evidence, PitLossEvidence):
            raise PitLossError("Invalid evidence classification.")

        if any(not isinstance(profile, PitLossConditionProfile) for profile in self.profiles):
            raise PitLossError("Invalid condition profile.")

        conditions = [profile.condition for profile in self.profiles]

        if len(set(conditions)) != len(conditions):
            raise PitLossError("Duplicate condition profiles.")

        if PitTrackCondition.GREEN not in conditions:
            raise PitLossError("A green-flag profile is required.")

        if self.source_fingerprint is not None:
            validate_digest(
                "source_fingerprint",
                self.source_fingerprint,
            )

        if self.evidence is not PitLossEvidence.ASSUMED and self.source_fingerprint is None:
            raise PitLossError("Evidence requires source provenance.")

    def profile_for(
        self,
        condition: PitTrackCondition,
    ) -> PitLossConditionProfile:
        validate_pit_condition(condition)

        for profile in self.profiles:
            if profile.condition is condition:
                return profile

        raise PitLossError(f"No pit-loss profile for condition: {condition.value}")

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_LOSS_VERSION,
            "circuit_id": self.circuit_id,
            "profiles": [
                profile.payload()
                for profile in sorted(
                    self.profiles,
                    key=lambda item: item.condition.value,
                )
            ],
            "evidence": self.evidence.value,
            "source_fingerprint": self.source_fingerprint,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitLossRequest:
    """Pit-loss scenario for a particular circuit and race lap."""

    circuit_id: str
    race_lap: int
    condition: PitTrackCondition
    additional_delay_seconds: float = 0.0

    def __post_init__(self) -> None:
        validate_identifier("circuit_id", self.circuit_id)

        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_pit_condition(self.condition)

        validate_finite_number(
            "additional_delay_seconds",
            self.additional_delay_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "circuit_id": self.circuit_id,
            "race_lap": self.race_lap,
            "condition": self.condition.value,
            "additional_delay_seconds": (self.additional_delay_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitLossConfig:
    """Supported operational domain for pit-loss calculations."""

    maximum_absolute_loss_seconds: float = 180.0
    maximum_gross_seconds: float = 300.0
    maximum_additional_delay_seconds: float = 120.0

    def __post_init__(self) -> None:
        for name, value in (
            (
                "maximum_absolute_loss_seconds",
                self.maximum_absolute_loss_seconds,
            ),
            (
                "maximum_gross_seconds",
                self.maximum_gross_seconds,
            ),
            (
                "maximum_additional_delay_seconds",
                self.maximum_additional_delay_seconds,
            ),
        ):
            validate_finite_number(name, value, minimum=0.0)

            if value <= 0.0:
                raise PitLossError(f"{name} must be positive.")

    def payload(self) -> dict[str, object]:
        return {
            "maximum_absolute_loss_seconds": (self.maximum_absolute_loss_seconds),
            "maximum_gross_seconds": self.maximum_gross_seconds,
            "maximum_additional_delay_seconds": (self.maximum_additional_delay_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
