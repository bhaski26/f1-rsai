"""Sequential same-lap field evolution under declared race conditions."""

from dataclasses import dataclass, field
from math import fsum

from f1_rsai.modeling.pit_field_compression import (
    PitFieldCompressionConfig,
    PitFieldEntry,
    PitFieldSnapshot,
    compress_field,
)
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
class PitFieldEvolutionConfig:
    """Explicit assumptions for compression and restart penalties."""

    compression: PitFieldCompressionConfig = field(default_factory=PitFieldCompressionConfig)
    safety_car_restart_loss_seconds: float = 1.0
    virtual_safety_car_restart_loss_seconds: float = 0.3

    def __post_init__(self) -> None:
        if not isinstance(
            self.compression,
            PitFieldCompressionConfig,
        ):
            raise PitNeutralizationError("Invalid field compression configuration.")

        validate_finite_number(
            "safety_car_restart_loss_seconds",
            self.safety_car_restart_loss_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "virtual_safety_car_restart_loss_seconds",
            self.virtual_safety_car_restart_loss_seconds,
            minimum=0.0,
        )

    def restart_loss(
        self,
        previous: PitTrackCondition,
        current: PitTrackCondition,
    ) -> float:
        if current != PitTrackCondition.GREEN:
            return 0.0

        if previous == PitTrackCondition.SAFETY_CAR:
            return self.safety_car_restart_loss_seconds

        if previous == PitTrackCondition.VIRTUAL_SAFETY_CAR:
            return self.virtual_safety_car_restart_loss_seconds

        return 0.0

    def payload(self) -> dict[str, object]:
        return {
            "compression_fingerprint": (self.compression.fingerprint()),
            "safety_car_restart_loss_seconds": (self.safety_car_restart_loss_seconds),
            "virtual_safety_car_restart_loss_seconds": (
                self.virtual_safety_car_restart_loss_seconds
            ),
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitFieldLapInput:
    """One driver's declared elapsed time for a future race lap."""

    driver_id: str
    driving_time_seconds: float
    pit_loss_seconds: float = 0.0
    pitted: bool = False

    def __post_init__(self) -> None:
        validate_identifier(
            "driver_id",
            self.driver_id,
        )

        validate_finite_number(
            "driving_time_seconds",
            self.driving_time_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "pit_loss_seconds",
            self.pit_loss_seconds,
        )

        if not isinstance(self.pitted, bool):
            raise PitNeutralizationError("Invalid pit-stop indicator.")

        if self.driving_time_seconds <= 0:
            raise PitNeutralizationError("Driving time must be positive.")

        if not self.pitted and self.pit_loss_seconds != 0:
            raise PitNeutralizationError("Pit loss requires a declared pit stop.")

        validate_finite_number(
            "total_time_seconds",
            self.total_time_seconds,
            minimum=0.0,
        )

        if self.total_time_seconds <= 0:
            raise PitNeutralizationError("Total lap time must be positive.")

    @property
    def total_time_seconds(self) -> float:
        return fsum(
            (
                self.driving_time_seconds,
                self.pit_loss_seconds,
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "driving_time_seconds": self.driving_time_seconds,
            "pit_loss_seconds": self.pit_loss_seconds,
            "pitted": self.pitted,
            "total_time_seconds": self.total_time_seconds,
        }


@dataclass(frozen=True, slots=True)
class PitFieldLapScenario:
    """Declared inputs for all drivers at one timing boundary."""

    race_lap: int
    condition: PitTrackCondition
    drivers: tuple[PitFieldLapInput, ...]

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        if not isinstance(self.condition, PitTrackCondition):
            raise PitNeutralizationError("Invalid field condition.")

        if self.condition not in SUPPORTED_CONDITIONS:
            raise PitNeutralizationError("Unsupported field condition.")

        if not isinstance(self.drivers, tuple):
            raise PitNeutralizationError("Field lap inputs must be a tuple.")

        if not self.drivers:
            raise PitNeutralizationError("Field lap inputs cannot be empty.")

        seen: set[str] = set()

        for driver in self.drivers:
            if not isinstance(driver, PitFieldLapInput):
                raise PitNeutralizationError("Invalid driver lap input.")

            if driver.driver_id in seen:
                raise PitNeutralizationError("Duplicate driver lap input.")

            seen.add(driver.driver_id)

    def input_for(
        self,
        driver_id: str,
    ) -> PitFieldLapInput:
        for driver in self.drivers:
            if driver.driver_id == driver_id:
                return driver

        raise PitNeutralizationError(f"Missing driver lap input: {driver_id}")

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "condition": self.condition.value,
            "drivers": [
                driver.payload()
                for driver in sorted(
                    self.drivers,
                    key=lambda item: item.driver_id,
                )
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def advance_field(
    before: PitFieldSnapshot,
    lap: PitFieldLapScenario,
    previous_condition: PitTrackCondition,
    configuration: PitFieldEvolutionConfig,
) -> tuple[PitFieldSnapshot, PitFieldSnapshot]:
    """Advance relative timing and then apply declared compression."""

    if not isinstance(previous_condition, PitTrackCondition):
        raise PitNeutralizationError("Invalid previous condition.")

    if previous_condition not in SUPPORTED_CONDITIONS:
        raise PitNeutralizationError("Unsupported previous condition.")

    if lap.race_lap != before.race_lap + 1:
        raise PitNeutralizationError("Field evolution requires consecutive laps.")

    if set(before.driver_order) != {driver.driver_id for driver in lap.drivers}:
        raise PitNeutralizationError("Field membership changed.")

    restart_loss = configuration.restart_loss(
        previous_condition,
        lap.condition,
    )

    arrivals: list[tuple[float, int, str]] = []

    for position, entry in enumerate(before.entries):
        driver = lap.input_for(entry.driver_id)

        arrival = fsum(
            (
                entry.gap_to_leader_seconds,
                driver.total_time_seconds,
                restart_loss,
            )
        )

        validate_finite_number(
            "relative_arrival_seconds",
            arrival,
            minimum=0.0,
        )

        arrivals.append(
            (
                arrival,
                position,
                entry.driver_id,
            )
        )

    arrivals.sort()

    leader_arrival = arrivals[0][0]

    raw = PitFieldSnapshot(
        race_lap=lap.race_lap,
        entries=tuple(
            PitFieldEntry(
                driver_id=driver_id,
                gap_to_leader_seconds=(arrival - leader_arrival),
            )
            for arrival, _, driver_id in arrivals
        ),
    )

    compressed = compress_field(
        raw,
        lap.condition,
        configuration.compression,
    )

    return raw, compressed


@dataclass(frozen=True, slots=True)
class PitFieldTransition:
    """Auditable transition between consecutive field snapshots."""

    before: PitFieldSnapshot
    lap: PitFieldLapScenario
    previous_condition: PitTrackCondition
    configuration: PitFieldEvolutionConfig
    uncompressed: PitFieldSnapshot
    after: PitFieldSnapshot

    def __post_init__(self) -> None:
        expected_raw, expected_after = advance_field(
            self.before,
            self.lap,
            self.previous_condition,
            self.configuration,
        )

        if self.uncompressed != expected_raw:
            raise PitNeutralizationError("Uncompressed field evolution is inconsistent.")

        if self.after != expected_after:
            raise PitNeutralizationError("Compressed field evolution is inconsistent.")

    @property
    def restart_loss_seconds(self) -> float:
        return self.configuration.restart_loss(
            self.previous_condition,
            self.lap.condition,
        )

    @property
    def compression_seconds(self) -> float:
        return max(
            0.0,
            self.uncompressed.field_spread_seconds - self.after.field_spread_seconds,
        )

    @property
    def order_changed(self) -> bool:
        return self.before.driver_order != self.after.driver_order

    def position_change_for(
        self,
        driver_id: str,
    ) -> int:
        self.before.gap_for(driver_id)

        return self.before.driver_order.index(driver_id) - self.after.driver_order.index(driver_id)

    @property
    def pit_affected(self) -> bool:
        return any(driver.pitted for driver in self.lap.drivers)

    def payload(self) -> dict[str, object]:
        return {
            "before_fingerprint": self.before.fingerprint(),
            "lap_fingerprint": self.lap.fingerprint(),
            "previous_condition": self.previous_condition.value,
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "uncompressed_fingerprint": (self.uncompressed.fingerprint()),
            "after_fingerprint": self.after.fingerprint(),
            "restart_loss_seconds": self.restart_loss_seconds,
            "compression_seconds": self.compression_seconds,
            "order_changed": self.order_changed,
            "pit_affected": self.pit_affected,
            "physical_overtakes_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitFieldEvolutionModel:
    """Advance a declared same-lap field by one race lap."""

    def __init__(
        self,
        configuration: PitFieldEvolutionConfig | None = None,
    ) -> None:
        self.configuration = (
            configuration if configuration is not None else PitFieldEvolutionConfig()
        )

    def advance(
        self,
        before: PitFieldSnapshot,
        lap: PitFieldLapScenario,
        previous_condition: PitTrackCondition,
    ) -> PitFieldTransition:
        raw, after = advance_field(
            before,
            lap,
            previous_condition,
            self.configuration,
        )

        return PitFieldTransition(
            before=before,
            lap=lap,
            previous_condition=previous_condition,
            configuration=self.configuration,
            uncompressed=raw,
            after=after,
        )
