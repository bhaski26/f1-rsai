"""Integrate safety-car compression with event lap adjustments."""

from dataclasses import replace
from typing import Protocol, TypeVar

from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.race_compression_accounting import (
    CompressionAccountingModel,
    CompressionDelayBudget,
)
from f1_rsai.modeling.race_safety_car_compression import (
    SafetyCarCompressionConfig,
    SafetyCarCompressionModel,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
)


class NeutralizationAdjustment(Protocol):
    @property
    def driver_id(self) -> str: ...

    @property
    def neutralization_delay_seconds(self) -> float: ...


AdjustmentT = TypeVar(
    "AdjustmentT",
    bound=NeutralizationAdjustment,
)


def calculate_compression_reductions(
    provisional_state: VehicleSimulationState,
    adjustments: tuple[AdjustmentT, ...],
    configuration: SafetyCarCompressionConfig | None = None,
) -> dict[str, float]:
    if provisional_state.race.track_condition != PitTrackCondition.SAFETY_CAR:
        return {}

    compression = SafetyCarCompressionModel(configuration).evaluate(provisional_state)

    budgets = tuple(
        CompressionDelayBudget(
            driver_id=adjustment.driver_id,
            neutralization_delay_seconds=(adjustment.neutralization_delay_seconds),
        )
        for adjustment in adjustments
    )

    accounting = CompressionAccountingModel().evaluate(
        compression,
        budgets,
    )

    return {item.driver_id: item.applied_reduction_seconds for item in accounting.adjustments}


def projected_neutralization_state(
    state: VehicleSimulationState,
    reductions: dict[str, float],
) -> VehicleSimulationState:
    if not reductions:
        return state

    drivers = tuple(
        replace(
            driver,
            elapsed_time_seconds=(
                driver.elapsed_time_seconds - reductions.get(driver.driver_id, 0.0)
            ),
        )
        for driver in state.race.drivers
    )

    return replace(
        state,
        race=replace(
            state.race,
            drivers=drivers,
        ),
    )
