"""Paired race-clock accounting from completed, verified simulation crossings."""

from __future__ import annotations

from enum import StrEnum
from math import fsum, isclose
from typing import Literal

from pydantic import model_validator

from f1_rsai.data.canonical_race import NonNegativeInteger
from f1_rsai.data.telemetry_contract import (
    FiniteMeasurement,
    TelemetryModel,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloResult,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
)
from f1_rsai.modeling.race_timed_contract import (
    TimedRaceResult,
    TimedTransitionKind,
    next_crossing,
)


class RaceTimeFactor(StrEnum):
    REFERENCE_PACE = "reference_pace"
    COMPOUND_OFFSET = "compound_offset"
    TYRE_DEGRADATION = "tyre_degradation"
    FUEL_EFFECT = "fuel_effect"
    TRAFFIC = "traffic"
    PIT_LOSS = "pit_loss"
    WEATHER = "weather"
    TYRE_WEATHER = "tyre_weather"
    NEUTRALIZATION = "neutralization"
    RESTART = "restart"
    INCIDENT = "incident"
    OVERTAKING = "overtaking"
    BETWEEN_CROSSINGS = "between_crossings"


class RaceFactorValue(TelemetryModel):
    factor: RaceTimeFactor
    seconds: FiniteMeasurement


class CrossingClockAccounting(TelemetryModel):
    completed_laps: NonNegativeInteger

    elapsed_change_seconds: FiniteMeasurement

    factors: tuple[RaceFactorValue, ...]

    @model_validator(mode="after")
    def validate_accounting(self) -> CrossingClockAccounting:
        if tuple(item.factor for item in self.factors) != tuple(RaceTimeFactor):
            raise RaceSimulationError("Incomplete crossing-clock factors.")

        if self.elapsed_change_seconds < 0.0 or not isclose(
            fsum(item.seconds for item in self.factors),
            self.elapsed_change_seconds,
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            raise RaceSimulationError("Crossing-clock accounting does not balance.")

        return self


class PairedTimeAttribution(TelemetryModel):
    """Baseline minus alternative, restricted to comparable finished distances."""

    trial_count: NonNegativeInteger

    comparable_trial_indices: tuple[
        NonNegativeInteger,
        ...,
    ]

    excluded_nonfinish_count: NonNegativeInteger

    excluded_distance_count: NonNegativeInteger

    mean_time_gain_seconds: FiniteMeasurement | None

    mean_factor_gains: tuple[RaceFactorValue, ...]

    scope: Literal["completed_crossing_clock_accounting"] = "completed_crossing_clock_accounting"

    causal_attribution: Literal[False] = False

    @model_validator(mode="after")
    def validate_attribution(self) -> PairedTimeAttribution:
        indices = self.comparable_trial_indices

        if (
            self.trial_count == 0
            or indices != tuple(sorted(set(indices)))
            or any(index >= self.trial_count for index in indices)
            or (len(indices) + self.excluded_nonfinish_count + self.excluded_distance_count)
            != self.trial_count
        ):
            raise RaceSimulationError("Invalid paired attribution trial accounting.")

        if not indices:
            if self.mean_time_gain_seconds is not None or self.mean_factor_gains:
                raise RaceSimulationError("No comparable trials for time attribution.")

            return self

        if (
            self.mean_time_gain_seconds is None
            or tuple(item.factor for item in self.mean_factor_gains) != tuple(RaceTimeFactor)
            or not isclose(
                fsum(item.seconds for item in self.mean_factor_gains),
                self.mean_time_gain_seconds,
                rel_tol=1e-9,
                abs_tol=1e-6,
            )
        ):
            raise RaceSimulationError("Paired time attribution does not balance.")

        return self

    @property
    def comparable_trial_count(self) -> int:
        return len(self.comparable_trial_indices)


def account_completed_crossings(
    branch: TimedRaceResult,
    driver_id: str,
) -> CrossingClockAccounting:
    """Account for committed laps, including the full length of an in-flight lap."""

    initial = branch.initial_state.vehicle.race.driver_for(driver_id)

    final = branch.final_state.vehicle.race.driver_for(driver_id)

    previous_elapsed = initial.elapsed_time_seconds

    completed = 0

    amounts: dict[
        RaceTimeFactor,
        list[float],
    ] = {factor: [] for factor in RaceTimeFactor}

    for transition in branch.transitions:
        if transition.kind != TimedTransitionKind.CROSSING:
            continue

        if transition.prepared is None:
            raise RaceSimulationError("Crossing lacks prepared simulation state.")

        proposal = next_crossing(transition.prepared)

        if proposal.driver_id != driver_id:
            continue

        lap = proposal.lap

        dynamics = lap.dynamics

        adjustment = proposal.adjustment

        gap = proposal.start_seconds - previous_elapsed

        if gap < -1e-9:
            raise RaceSimulationError("Crossing starts before previous crossing.")

        values = (
            dynamics.before.reference_lap_time_seconds,
            dynamics.compound_offset_seconds,
            dynamics.degradation_seconds,
            dynamics.fuel_effect_seconds,
            lap.traffic_loss_seconds,
            lap.pit_loss_seconds,
            adjustment.weather_delay_seconds,
            adjustment.tyre_weather_penalty_seconds,
            adjustment.neutralization_delay_seconds,
            adjustment.restart_loss_seconds,
            adjustment.incident_delay_seconds,
            adjustment.overtaking_loss_seconds,
            gap,
        )

        for factor, value in zip(
            RaceTimeFactor,
            values,
            strict=True,
        ):
            amounts[factor].append(value)

        previous_elapsed = proposal.finish_seconds

        completed += 1

    if completed != final.completed_laps - initial.completed_laps or not isclose(
        previous_elapsed,
        final.elapsed_time_seconds,
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        raise RaceSimulationError("Crossing accounting disagrees with terminal state.")

    return CrossingClockAccounting(
        completed_laps=completed,
        elapsed_change_seconds=(final.elapsed_time_seconds - initial.elapsed_time_seconds),
        factors=tuple(
            RaceFactorValue(
                factor=factor,
                seconds=fsum(values),
            )
            for factor, values in amounts.items()
        ),
    )


def attribute_paired_time(
    result: MidRaceMonteCarloResult,
    baseline_id: str,
    alternative_id: str,
    driver_id: str,
) -> PairedTimeAttribution:
    """Do not compare elapsed time for retired drivers or different distances."""

    comparison = result.compare(
        baseline_id,
        alternative_id,
        driver_id,
    )

    baseline_index = result.alternative_index(baseline_id)

    alternative_index = result.alternative_index(alternative_id)

    baseline = result.distribution_for(
        baseline_id,
        driver_id,
    )

    alternative = result.distribution_for(
        alternative_id,
        driver_id,
    )

    indices: list[int] = []

    nonfinish = 0

    distance = 0

    gains: list[float] = []

    factors: dict[
        RaceTimeFactor,
        list[float],
    ] = {factor: [] for factor in RaceTimeFactor}

    for index, (
        trial,
        before,
        after,
        time_gain,
    ) in enumerate(
        zip(
            result.trials,
            baseline.outcomes,
            alternative.outcomes,
            comparison.time_gains_seconds,
            strict=True,
        )
    ):
        if (
            before.status != SimulationDriverStatus.FINISHED
            or after.status != SimulationDriverStatus.FINISHED
        ):
            nonfinish += 1
            continue

        if before.completed_laps != after.completed_laps:
            distance += 1
            continue

        if time_gain is None:
            raise RaceSimulationError("Comparable pair has no elapsed-time difference.")

        a = account_completed_crossings(
            trial.branches[baseline_index],
            driver_id,
        )

        b = account_completed_crossings(
            trial.branches[alternative_index],
            driver_id,
        )

        if a.completed_laps != b.completed_laps or not isclose(
            a.elapsed_change_seconds - b.elapsed_change_seconds,
            time_gain,
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            raise RaceSimulationError("Paired time accounting disagrees with outcomes.")

        indices.append(index)

        gains.append(time_gain)

        for before_factor, after_factor in zip(
            a.factors,
            b.factors,
            strict=True,
        ):
            factors[before_factor.factor].append(before_factor.seconds - after_factor.seconds)

    return PairedTimeAttribution(
        trial_count=result.trial_count,
        comparable_trial_indices=tuple(indices),
        excluded_nonfinish_count=nonfinish,
        excluded_distance_count=distance,
        mean_time_gain_seconds=(fsum(gains) / len(gains) if gains else None),
        mean_factor_gains=(
            tuple(
                RaceFactorValue(
                    factor=factor,
                    seconds=fsum(values) / len(gains),
                )
                for factor, values in factors.items()
            )
            if gains
            else ()
        ),
    )
