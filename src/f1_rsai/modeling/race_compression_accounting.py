"""Account for safety-car compression within available lap delays."""

from dataclasses import dataclass
from math import fsum

from f1_rsai.modeling.race_safety_car_compression import (
    SafetyCarCompressionResult,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class CompressionDelayBudget:
    driver_id: str
    neutralization_delay_seconds: float

    def __post_init__(self) -> None:
        require_identifier(
            "driver_id",
            self.driver_id,
        )

        validate_finite_number(
            "neutralization_delay_seconds",
            self.neutralization_delay_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "neutralization_delay_seconds": (self.neutralization_delay_seconds),
        }


@dataclass(frozen=True, slots=True)
class CompressionDelayAdjustment:
    driver_id: str
    requested_reduction_seconds: float
    available_delay_seconds: float
    applied_reduction_seconds: float

    def __post_init__(self) -> None:
        require_identifier(
            "driver_id",
            self.driver_id,
        )

        for name, value in (
            (
                "requested_reduction_seconds",
                self.requested_reduction_seconds,
            ),
            (
                "available_delay_seconds",
                self.available_delay_seconds,
            ),
            (
                "applied_reduction_seconds",
                self.applied_reduction_seconds,
            ),
        ):
            validate_finite_number(
                name,
                value,
                minimum=0.0,
            )

        if self.applied_reduction_seconds > min(
            self.requested_reduction_seconds,
            self.available_delay_seconds,
        ):
            raise RaceSimulationError("Compression exceeds available reduction budget.")

    @property
    def remaining_delay_seconds(self) -> float:
        return self.available_delay_seconds - self.applied_reduction_seconds

    @property
    def unapplied_reduction_seconds(self) -> float:
        return self.requested_reduction_seconds - self.applied_reduction_seconds

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "requested_reduction_seconds": (self.requested_reduction_seconds),
            "available_delay_seconds": (self.available_delay_seconds),
            "applied_reduction_seconds": (self.applied_reduction_seconds),
            "remaining_delay_seconds": (self.remaining_delay_seconds),
            "unapplied_reduction_seconds": (self.unapplied_reduction_seconds),
        }


def allocate_compression_delays(
    compression: SafetyCarCompressionResult,
    budgets: tuple[CompressionDelayBudget, ...],
) -> tuple[CompressionDelayAdjustment, ...]:
    if not isinstance(budgets, tuple):
        raise TypeError("Compression budgets must be immutable.")

    budget_by_driver = {budget.driver_id: budget for budget in budgets}

    if len(budget_by_driver) != len(budgets):
        raise RaceSimulationError("Duplicate compression delay budgets.")

    known_drivers = {driver.driver_id for driver in compression.state.race.drivers}

    if not set(budget_by_driver).issubset(known_drivers):
        raise RaceSimulationError("Unknown compression budget driver.")

    adjustments = []

    previous_original_gap = 0.0
    previous_applied_reduction = 0.0

    for item in compression.adjustments:
        budget = budget_by_driver.get(item.driver_id)

        if budget is None:
            raise RaceSimulationError("Missing compression delay budget.")

        original_following_gap = item.original_gap_seconds - previous_original_gap

        maximum_order_preserving_reduction = previous_applied_reduction + original_following_gap

        reduction = min(
            item.gap_reduction_seconds,
            budget.neutralization_delay_seconds,
            maximum_order_preserving_reduction,
        )

        adjustments.append(
            CompressionDelayAdjustment(
                driver_id=item.driver_id,
                requested_reduction_seconds=(item.gap_reduction_seconds),
                available_delay_seconds=(budget.neutralization_delay_seconds),
                applied_reduction_seconds=reduction,
            )
        )

        previous_original_gap = item.original_gap_seconds

        previous_applied_reduction = reduction

    return tuple(adjustments)


@dataclass(frozen=True, slots=True)
class CompressionAccountingResult:
    compression: SafetyCarCompressionResult
    budgets: tuple[CompressionDelayBudget, ...]
    adjustments: tuple[CompressionDelayAdjustment, ...]

    def __post_init__(self) -> None:
        expected = allocate_compression_delays(
            self.compression,
            self.budgets,
        )

        if self.adjustments != expected:
            raise RaceSimulationError("Compression accounting replay mismatch.")

    @property
    def total_requested_reduction_seconds(self) -> float:
        return fsum(item.requested_reduction_seconds for item in self.adjustments)

    @property
    def total_applied_reduction_seconds(self) -> float:
        return fsum(item.applied_reduction_seconds for item in self.adjustments)

    @property
    def total_unapplied_reduction_seconds(self) -> float:
        return fsum(item.unapplied_reduction_seconds for item in self.adjustments)

    @property
    def applied(self) -> bool:
        return self.total_applied_reduction_seconds > 0.0

    def reduction_for(
        self,
        driver_id: str,
    ) -> float:
        for item in self.adjustments:
            if item.driver_id == driver_id:
                return item.applied_reduction_seconds

        return 0.0

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "compression_fingerprint": (self.compression.fingerprint()),
            "budgets": [budget.payload() for budget in self.budgets],
            "adjustments": [item.payload() for item in self.adjustments],
            "total_requested_reduction_seconds": (self.total_requested_reduction_seconds),
            "total_applied_reduction_seconds": (self.total_applied_reduction_seconds),
            "total_unapplied_reduction_seconds": (self.total_unapplied_reduction_seconds),
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class CompressionAccountingModel:
    """Allocate compression without exceeding neutralization delays."""

    def evaluate(
        self,
        compression: SafetyCarCompressionResult,
        budgets: tuple[CompressionDelayBudget, ...],
    ) -> CompressionAccountingResult:
        return CompressionAccountingResult(
            compression=compression,
            budgets=budgets,
            adjustments=allocate_compression_delays(
                compression,
                budgets,
            ),
        )
