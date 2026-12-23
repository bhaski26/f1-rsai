"""Assumption-based Safety Car field-gap compression."""

from dataclasses import dataclass
from math import isclose

from f1_rsai.modeling.pit_neutralization_contract import (
    SUPPORTED_CONDITIONS,
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitFieldCompressionConfig:
    """Explicit assumptions for same-lap field compression."""

    safety_car_retained_gap_fraction: float = 0.5
    minimum_adjacent_gap_seconds: float = 0.3

    def __post_init__(self) -> None:
        validate_finite_number(
            "safety_car_retained_gap_fraction",
            self.safety_car_retained_gap_fraction,
            minimum=0.0,
            maximum=1.0,
        )

        validate_finite_number(
            "minimum_adjacent_gap_seconds",
            self.minimum_adjacent_gap_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "safety_car_retained_gap_fraction": (self.safety_car_retained_gap_fraction),
            "minimum_adjacent_gap_seconds": (self.minimum_adjacent_gap_seconds),
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitFieldEntry:
    """One same-lap driver's timing gap to the field leader."""

    driver_id: str
    gap_to_leader_seconds: float

    def __post_init__(self) -> None:
        validate_identifier(
            "driver_id",
            self.driver_id,
        )

        validate_finite_number(
            "gap_to_leader_seconds",
            self.gap_to_leader_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "gap_to_leader_seconds": (self.gap_to_leader_seconds),
        }


@dataclass(frozen=True, slots=True)
class PitFieldSnapshot:
    """Ordered same-lap field at a common timing boundary."""

    race_lap: int
    entries: tuple[PitFieldEntry, ...]

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        if not isinstance(self.entries, tuple):
            raise PitNeutralizationError("Field entries must be a tuple.")

        if not self.entries:
            raise PitNeutralizationError("Field snapshot cannot be empty.")

        seen: set[str] = set()
        previous_gap = 0.0

        for entry in self.entries:
            if not isinstance(entry, PitFieldEntry):
                raise PitNeutralizationError("Invalid field entry.")

            if entry.driver_id in seen:
                raise PitNeutralizationError("Duplicate driver in field snapshot.")

            if entry.gap_to_leader_seconds < previous_gap:
                raise PitNeutralizationError("Field entries must follow timing order.")

            seen.add(entry.driver_id)
            previous_gap = entry.gap_to_leader_seconds

        if self.entries[0].gap_to_leader_seconds != 0:
            raise PitNeutralizationError("Field leader must have zero gap.")

    @property
    def field_spread_seconds(self) -> float:
        return self.entries[-1].gap_to_leader_seconds

    @property
    def driver_order(self) -> tuple[str, ...]:
        return tuple(entry.driver_id for entry in self.entries)

    def gap_for(self, driver_id: str) -> float:
        for entry in self.entries:
            if entry.driver_id == driver_id:
                return entry.gap_to_leader_seconds

        raise PitNeutralizationError(f"Driver not present in field: {driver_id}")

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "entries": [entry.payload() for entry in self.entries],
            "field_spread_seconds": self.field_spread_seconds,
            "same_lap_field_assumed": True,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def compress_field(
    snapshot: PitFieldSnapshot,
    condition: PitTrackCondition,
    configuration: PitFieldCompressionConfig,
) -> PitFieldSnapshot:
    """Compress adjacent gaps without increasing them or changing order."""

    if not isinstance(condition, PitTrackCondition):
        raise PitNeutralizationError("Invalid field condition.")

    if condition not in SUPPORTED_CONDITIONS:
        raise PitNeutralizationError("Unsupported field condition.")

    if condition != PitTrackCondition.SAFETY_CAR:
        return snapshot

    entries: list[PitFieldEntry] = [snapshot.entries[0]]

    previous_original_gap = 0.0
    compressed_gap = 0.0

    for entry in snapshot.entries[1:]:
        adjacent_gap = entry.gap_to_leader_seconds - previous_original_gap

        retained_gap = min(
            adjacent_gap,
            max(
                configuration.minimum_adjacent_gap_seconds,
                adjacent_gap * configuration.safety_car_retained_gap_fraction,
            ),
        )

        compressed_gap += retained_gap

        entries.append(
            PitFieldEntry(
                driver_id=entry.driver_id,
                gap_to_leader_seconds=compressed_gap,
            )
        )

        previous_original_gap = entry.gap_to_leader_seconds

    return PitFieldSnapshot(
        race_lap=snapshot.race_lap,
        entries=tuple(entries),
    )


@dataclass(frozen=True, slots=True)
class PitFieldCompressionResult:
    before: PitFieldSnapshot
    after: PitFieldSnapshot
    condition: PitTrackCondition
    configuration: PitFieldCompressionConfig

    def __post_init__(self) -> None:
        expected = compress_field(
            self.before,
            self.condition,
            self.configuration,
        )

        if self.after != expected:
            raise PitNeutralizationError("Compressed field does not match configured assumptions.")

        if self.before.driver_order != self.after.driver_order:
            raise PitNeutralizationError("Field compression cannot change driver order.")

        if self.after.field_spread_seconds > (self.before.field_spread_seconds + 1e-10):
            raise PitNeutralizationError("Field compression cannot increase field spread.")

    @property
    def compression_seconds(self) -> float:
        difference = self.before.field_spread_seconds - self.after.field_spread_seconds

        return (
            0.0
            if isclose(
                difference,
                0.0,
                abs_tol=1e-10,
            )
            else difference
        )

    @property
    def compression_fraction(self) -> float:
        original = self.before.field_spread_seconds

        if original == 0:
            return 0.0

        return self.compression_seconds / original

    def gap_reduction_for(
        self,
        driver_id: str,
    ) -> float:
        return self.before.gap_for(driver_id) - self.after.gap_for(driver_id)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "before_fingerprint": self.before.fingerprint(),
            "after_fingerprint": self.after.fingerprint(),
            "condition": self.condition.value,
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "compression_seconds": self.compression_seconds,
            "compression_fraction": self.compression_fraction,
            "driver_order_preserved": True,
            "absolute_elapsed_time_adjusted": False,
            "lapped_traffic_modeled": False,
            "physical_safety_car_queue_modeled": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitFieldCompressionModel:
    """Evaluate deterministic relative-gap compression."""

    def __init__(
        self,
        configuration: PitFieldCompressionConfig | None = None,
    ) -> None:
        self.configuration = (
            configuration if configuration is not None else PitFieldCompressionConfig()
        )

    def evaluate(
        self,
        snapshot: PitFieldSnapshot,
        condition: PitTrackCondition,
    ) -> PitFieldCompressionResult:
        return PitFieldCompressionResult(
            before=snapshot,
            after=compress_field(
                snapshot,
                condition,
                self.configuration,
            ),
            condition=condition,
            configuration=self.configuration,
        )
