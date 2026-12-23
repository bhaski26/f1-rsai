"""Deterministic safety-car field compression for race simulation."""

from dataclasses import dataclass, replace
from math import isclose

from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
    require_identifier,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class SafetyCarCompressionConfig:
    compression_fraction: float = 0.5
    target_following_gap_seconds: float = 0.8
    maximum_gap_reduction_seconds: float = 30.0

    def __post_init__(self) -> None:
        validate_finite_number(
            "compression_fraction",
            self.compression_fraction,
            minimum=0.0,
            maximum=1.0,
        )

        validate_finite_number(
            "target_following_gap_seconds",
            self.target_following_gap_seconds,
            minimum=0.001,
        )

        validate_finite_number(
            "maximum_gap_reduction_seconds",
            self.maximum_gap_reduction_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "compression_fraction": self.compression_fraction,
            "target_following_gap_seconds": (self.target_following_gap_seconds),
            "maximum_gap_reduction_seconds": (self.maximum_gap_reduction_seconds),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class SafetyCarDriverCompression:
    driver_id: str
    original_gap_seconds: float
    compressed_gap_seconds: float

    def __post_init__(self) -> None:
        require_identifier(
            "driver_id",
            self.driver_id,
        )

        validate_finite_number(
            "original_gap_seconds",
            self.original_gap_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "compressed_gap_seconds",
            self.compressed_gap_seconds,
            minimum=0.0,
        )

        if self.compressed_gap_seconds > self.original_gap_seconds:
            raise RaceSimulationError("Compression cannot increase a driver gap.")

    @property
    def gap_reduction_seconds(self) -> float:
        return self.original_gap_seconds - self.compressed_gap_seconds

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "original_gap_seconds": self.original_gap_seconds,
            "compressed_gap_seconds": self.compressed_gap_seconds,
            "gap_reduction_seconds": self.gap_reduction_seconds,
        }


def calculate_field_compression(
    state: VehicleSimulationState,
    configuration: SafetyCarCompressionConfig,
) -> tuple[SafetyCarDriverCompression, ...]:
    if state.race.track_condition != PitTrackCondition.SAFETY_CAR:
        return ()

    active = tuple(
        driver
        for driver in state.race.classification
        if driver.status == SimulationDriverStatus.RUNNING
    )

    if not active:
        return ()

    leader = active[0]

    same_lap = tuple(driver for driver in active if driver.completed_laps == leader.completed_laps)

    adjustments = []

    previous_original_gap = 0.0
    previous_compressed_gap = 0.0

    for index, driver in enumerate(same_lap):
        original_gap = driver.elapsed_time_seconds - leader.elapsed_time_seconds

        if original_gap < 0.0:
            raise RaceSimulationError("Invalid safety-car field ordering.")

        if index == 0:
            compressed_gap = 0.0
        else:
            original_following_gap = original_gap - previous_original_gap

            excess_gap = max(
                0.0,
                original_following_gap - configuration.target_following_gap_seconds,
            )

            reduction = min(
                excess_gap * configuration.compression_fraction,
                configuration.maximum_gap_reduction_seconds,
            )

            compressed_following_gap = original_following_gap - reduction

            compressed_gap = previous_compressed_gap + compressed_following_gap

            compressed_gap = min(
                original_gap,
                compressed_gap,
            )

        adjustments.append(
            SafetyCarDriverCompression(
                driver_id=driver.driver_id,
                original_gap_seconds=original_gap,
                compressed_gap_seconds=compressed_gap,
            )
        )

        previous_original_gap = original_gap
        previous_compressed_gap = compressed_gap

    return tuple(adjustments)


@dataclass(frozen=True, slots=True)
class SafetyCarCompressionResult:
    state: VehicleSimulationState
    configuration: SafetyCarCompressionConfig
    adjustments: tuple[SafetyCarDriverCompression, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.adjustments, tuple):
            raise RaceSimulationError("Compression adjustments must be immutable.")

        expected = calculate_field_compression(
            self.state,
            self.configuration,
        )

        if self.adjustments != expected:
            raise RaceSimulationError("Safety-car compression replay mismatch.")

    @property
    def applied(self) -> bool:
        return any(adjustment.gap_reduction_seconds > 0.0 for adjustment in self.adjustments)

    @property
    def original_field_spread_seconds(self) -> float:
        if not self.adjustments:
            return 0.0

        return max(adjustment.original_gap_seconds for adjustment in self.adjustments)

    @property
    def compressed_field_spread_seconds(self) -> float:
        if not self.adjustments:
            return 0.0

        return max(adjustment.compressed_gap_seconds for adjustment in self.adjustments)

    @property
    def field_spread_reduction_seconds(self) -> float:
        return self.original_field_spread_seconds - self.compressed_field_spread_seconds

    def adjustment_for(
        self,
        driver_id: str,
    ) -> SafetyCarDriverCompression:
        for adjustment in self.adjustments:
            if adjustment.driver_id == driver_id:
                return adjustment

        raise RaceSimulationError("Driver has no safety-car compression adjustment.")

    def compressed_state(
        self,
    ) -> VehicleSimulationState:
        """Construct a separate projected timing state."""

        if not self.applied:
            return self.state

        reductions = {
            adjustment.driver_id: (adjustment.gap_reduction_seconds)
            for adjustment in self.adjustments
        }

        drivers = tuple(
            replace(
                driver,
                elapsed_time_seconds=(
                    driver.elapsed_time_seconds - reductions.get(driver.driver_id, 0.0)
                ),
            )
            for driver in self.state.race.drivers
        )

        projected_race = replace(
            self.state.race,
            drivers=drivers,
        )

        projected = replace(
            self.state,
            race=projected_race,
        )

        self._validate_projection(projected)

        return projected

    def _validate_projection(
        self,
        projected: VehicleSimulationState,
    ) -> None:
        original_order = tuple(driver.driver_id for driver in self.state.race.classification)

        projected_order = tuple(driver.driver_id for driver in projected.race.classification)

        if original_order != projected_order:
            raise RaceSimulationError("Safety-car compression changed classification.")

        if projected.entries != self.state.entries:
            raise RaceSimulationError("Compression changed vehicle state.")

        if not self.adjustments:
            return

        leader_id = self.adjustments[0].driver_id

        original_leader = self.state.race.driver_for(leader_id)

        projected_leader = projected.race.driver_for(leader_id)

        if original_leader != projected_leader:
            raise RaceSimulationError("Compression changed leader timing.")

        for adjustment in self.adjustments:
            driver = projected.race.driver_for(adjustment.driver_id)

            actual_gap = driver.elapsed_time_seconds - projected_leader.elapsed_time_seconds

            if not isclose(
                actual_gap,
                adjustment.compressed_gap_seconds,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise RaceSimulationError("Projected safety-car gap mismatch.")

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "state_fingerprint": self.state.fingerprint(),
            "configuration": self.configuration.payload(),
            "adjustments": [adjustment.payload() for adjustment in self.adjustments],
            "original_field_spread_seconds": (self.original_field_spread_seconds),
            "compressed_field_spread_seconds": (self.compressed_field_spread_seconds),
            "field_spread_reduction_seconds": (self.field_spread_reduction_seconds),
            "applied": self.applied,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class SafetyCarCompressionModel:
    """Calculate bounded, order-preserving field compression."""

    def __init__(
        self,
        configuration: SafetyCarCompressionConfig | None = None,
    ) -> None:
        self.configuration = configuration or SafetyCarCompressionConfig()

    def evaluate(
        self,
        state: VehicleSimulationState,
    ) -> SafetyCarCompressionResult:
        return SafetyCarCompressionResult(
            state=state,
            configuration=self.configuration,
            adjustments=calculate_field_compression(
                state,
                self.configuration,
            ),
        )
