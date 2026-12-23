"""Empirical finishing-position and race-time distributions."""

from dataclasses import dataclass
from math import fsum, sqrt

from f1_rsai.modeling.race_monte_carlo import (
    MonteCarloResult,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
    require_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class SimulationSampleStatistics:
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            raise RaceSimulationError("Statistical samples must be immutable.")

        if not self.values:
            raise RaceSimulationError("Statistical samples cannot be empty.")

        for value in self.values:
            validate_finite_number("sample_value", value)

    @property
    def sample_count(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float:
        return fsum(self.values) / self.sample_count

    @property
    def variance(self) -> float:
        mean = self.mean

        return fsum((value - mean) ** 2 for value in self.values) / self.sample_count

    @property
    def standard_deviation(self) -> float:
        return sqrt(self.variance)

    @property
    def sample_standard_deviation(self) -> float | None:
        if self.sample_count < 2:
            return None

        mean = self.mean

        return sqrt(fsum((value - mean) ** 2 for value in self.values) / (self.sample_count - 1))

    @property
    def standard_error(self) -> float | None:
        deviation = self.sample_standard_deviation

        if deviation is None:
            return None

        return deviation / sqrt(self.sample_count)

    @property
    def minimum(self) -> float:
        return min(self.values)

    @property
    def maximum(self) -> float:
        return max(self.values)

    def quantile(self, probability: float) -> float:
        validate_finite_number(
            "quantile_probability",
            probability,
            minimum=0.0,
            maximum=1.0,
        )

        ordered = sorted(self.values)

        position = probability * (len(ordered) - 1)

        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)

        fraction = position - lower

        return ordered[lower] + fraction * (ordered[upper] - ordered[lower])

    @property
    def median(self) -> float:
        return self.quantile(0.5)

    def payload(self) -> dict[str, object]:
        return {
            "sample_count": self.sample_count,
            "mean": self.mean,
            "variance": self.variance,
            "standard_deviation": self.standard_deviation,
            "sample_standard_deviation": (self.sample_standard_deviation),
            "standard_error": self.standard_error,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "median": self.median,
            "quantile_05": self.quantile(0.05),
            "quantile_95": self.quantile(0.95),
        }


@dataclass(frozen=True, slots=True)
class DriverTrialOutcome:
    trial_index: int
    driver_id: str
    position: int
    completed_laps: int
    elapsed_time_seconds: float
    status: SimulationDriverStatus
    pit_stops: int

    def __post_init__(self) -> None:
        validate_integer(
            "trial_index",
            self.trial_index,
        )

        require_identifier(
            "driver_id",
            self.driver_id,
        )

        validate_integer(
            "position",
            self.position,
            minimum=1,
        )

        validate_integer(
            "completed_laps",
            self.completed_laps,
        )

        validate_integer(
            "pit_stops",
            self.pit_stops,
        )

        validate_finite_number(
            "elapsed_time_seconds",
            self.elapsed_time_seconds,
            minimum=0.0,
        )

        if self.status not in (
            SimulationDriverStatus.FINISHED,
            SimulationDriverStatus.RETIRED,
        ):
            raise RaceSimulationError("Outcome requires a terminal driver status.")

    @property
    def retired(self) -> bool:
        return self.status == SimulationDriverStatus.RETIRED

    @property
    def finished(self) -> bool:
        return self.status == SimulationDriverStatus.FINISHED

    def payload(self) -> dict[str, object]:
        return {
            "trial_index": self.trial_index,
            "driver_id": self.driver_id,
            "position": self.position,
            "completed_laps": self.completed_laps,
            "elapsed_time_seconds": self.elapsed_time_seconds,
            "status": self.status.value,
            "pit_stops": self.pit_stops,
        }


@dataclass(frozen=True, slots=True)
class DriverOutcomeDistribution:
    driver_id: str
    field_size: int
    outcomes: tuple[DriverTrialOutcome, ...]

    def __post_init__(self) -> None:
        require_identifier(
            "driver_id",
            self.driver_id,
        )

        validate_integer(
            "field_size",
            self.field_size,
            minimum=1,
        )

        if not isinstance(self.outcomes, tuple):
            raise RaceSimulationError("Driver outcomes must be immutable.")

        if not self.outcomes:
            raise RaceSimulationError("Driver outcome distribution cannot be empty.")

        for index, outcome in enumerate(self.outcomes):
            if outcome.driver_id != self.driver_id:
                raise RaceSimulationError("Driver outcome identity mismatch.")

            if outcome.trial_index != index:
                raise RaceSimulationError("Driver outcome trial sequence mismatch.")

            if outcome.position > self.field_size:
                raise RaceSimulationError("Outcome position exceeds field size.")

    @property
    def trial_count(self) -> int:
        return len(self.outcomes)

    @property
    def finish_probability(self) -> float:
        return sum(outcome.finished for outcome in self.outcomes) / self.trial_count

    @property
    def retirement_probability(self) -> float:
        return sum(outcome.retired for outcome in self.outcomes) / self.trial_count

    def position_probability(self, position: int) -> float:
        validate_integer(
            "position",
            position,
            minimum=1,
        )

        if position > self.field_size:
            raise RaceSimulationError("Requested position exceeds field size.")

        return sum(outcome.position == position for outcome in self.outcomes) / self.trial_count

    @property
    def position_probabilities(self) -> tuple[float, ...]:
        return tuple(
            self.position_probability(position) for position in range(1, self.field_size + 1)
        )

    def top_k_probability(self, positions: int) -> float:
        validate_integer(
            "positions",
            positions,
            minimum=1,
        )

        return (
            sum(outcome.finished and outcome.position <= positions for outcome in self.outcomes)
            / self.trial_count
        )

    @property
    def win_probability(self) -> float:
        return self.top_k_probability(1)

    @property
    def podium_probability(self) -> float:
        return self.top_k_probability(3)

    @property
    def points_position_probability(self) -> float:
        return self.top_k_probability(10)

    @property
    def position_statistics(self) -> SimulationSampleStatistics:
        return SimulationSampleStatistics(
            tuple(float(outcome.position) for outcome in self.outcomes)
        )

    @property
    def expected_position(self) -> float:
        return self.position_statistics.mean

    @property
    def completed_race_time_statistics(
        self,
    ) -> SimulationSampleStatistics | None:
        times = tuple(outcome.elapsed_time_seconds for outcome in self.outcomes if outcome.finished)

        if not times:
            return None

        return SimulationSampleStatistics(times)

    @property
    def pit_stop_statistics(self) -> SimulationSampleStatistics:
        return SimulationSampleStatistics(
            tuple(float(outcome.pit_stops) for outcome in self.outcomes)
        )

    def payload(self) -> dict[str, object]:
        times = self.completed_race_time_statistics

        return {
            "driver_id": self.driver_id,
            "field_size": self.field_size,
            "trial_count": self.trial_count,
            "finish_probability": self.finish_probability,
            "retirement_probability": self.retirement_probability,
            "win_probability": self.win_probability,
            "podium_probability": self.podium_probability,
            "points_position_probability": (self.points_position_probability),
            "position_probabilities": list(self.position_probabilities),
            "expected_position": self.expected_position,
            "position_statistics": (self.position_statistics.payload()),
            "completed_race_time_statistics": (times.payload() if times is not None else None),
            "pit_stop_statistics": (self.pit_stop_statistics.payload()),
            "outcomes": [outcome.payload() for outcome in self.outcomes],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def driver_outcome_distribution(
    result: MonteCarloResult,
    driver_id: str,
) -> DriverOutcomeDistribution:
    if driver_id not in result.driver_ids:
        raise RaceSimulationError("Unknown Monte Carlo driver.")

    outcomes = []

    for trial in result.trials:
        final = trial.result.final_state

        classification = final.race.classification

        position = next(
            index
            for index, driver in enumerate(
                classification,
                start=1,
            )
            if driver.driver_id == driver_id
        )

        driver = final.race.driver_for(driver_id)
        entry = final.entry_for(driver_id)

        outcomes.append(
            DriverTrialOutcome(
                trial_index=trial.trial_index,
                driver_id=driver_id,
                position=position,
                completed_laps=driver.completed_laps,
                elapsed_time_seconds=driver.elapsed_time_seconds,
                status=driver.status,
                pit_stops=len(entry.executed_stops),
            )
        )

    return DriverOutcomeDistribution(
        driver_id=driver_id,
        field_size=len(result.driver_ids),
        outcomes=tuple(outcomes),
    )


@dataclass(frozen=True, slots=True)
class RaceOutcomeAnalysis:
    result: MonteCarloResult

    @property
    def distributions(
        self,
    ) -> tuple[DriverOutcomeDistribution, ...]:
        return tuple(
            driver_outcome_distribution(
                self.result,
                driver_id,
            )
            for driver_id in self.result.driver_ids
        )

    def distribution_for(
        self,
        driver_id: str,
    ) -> DriverOutcomeDistribution:
        return driver_outcome_distribution(
            self.result,
            driver_id,
        )

    @property
    def expected_classification(
        self,
    ) -> tuple[DriverOutcomeDistribution, ...]:
        return tuple(
            sorted(
                self.distributions,
                key=lambda item: (
                    item.expected_position,
                    item.driver_id,
                ),
            )
        )

    @property
    def expected_retirements(self) -> float:
        return fsum(distribution.retirement_probability for distribution in self.distributions)

    @property
    def no_finisher_probability(self) -> float:
        return (
            sum(
                not any(
                    driver.status == SimulationDriverStatus.FINISHED
                    for driver in trial.result.final_state.race.drivers
                )
                for trial in self.result.trials
            )
            / self.result.trial_count
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "result_fingerprint": self.result.fingerprint(),
            "expected_retirements": self.expected_retirements,
            "no_finisher_probability": self.no_finisher_probability,
            "drivers": [distribution.payload() for distribution in self.expected_classification],
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
