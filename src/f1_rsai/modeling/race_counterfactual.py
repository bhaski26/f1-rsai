"""Paired counterfactual strategy comparisons using common race events."""

from dataclasses import dataclass, replace
from math import fsum

from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.race_monte_carlo import (
    MonteCarloConfig,
    MonteCarloResult,
    MonteCarloTrial,
    SimulationRunner,
    derive_trial_seed,
    validate_workload,
)
from f1_rsai.modeling.race_outcome_distribution import (
    SimulationSampleStatistics,
    driver_outcome_distribution,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
    require_identifier,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventGenerator,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class CounterfactualStrategy:
    strategy_id: str
    driver_id: str
    stops: tuple[PlannedPitStop, ...]

    def __post_init__(self) -> None:
        require_identifier(
            "strategy_id",
            self.strategy_id,
        )

        require_identifier(
            "driver_id",
            self.driver_id,
        )

        if not isinstance(self.stops, tuple):
            raise RaceSimulationError("Counterfactual stops must be immutable.")

        if any(not isinstance(stop, PlannedPitStop) for stop in self.stops):
            raise RaceSimulationError("Invalid counterfactual stop.")

        laps = tuple(stop.pit_lap for stop in self.stops)

        if laps != tuple(sorted(set(laps))):
            raise RaceSimulationError("Counterfactual stops must be chronological.")

    def apply(
        self,
        state: VehicleSimulationState,
    ) -> VehicleSimulationState:
        driver = state.race.driver_for(self.driver_id)

        if driver.status != SimulationDriverStatus.RUNNING:
            raise RaceSimulationError("Counterfactual driver must be active.")

        for stop in self.stops:
            if not (driver.completed_laps < stop.pit_lap < state.race.configuration.scheduled_laps):
                raise RaceSimulationError("Counterfactual stop outside remaining race.")

        entries = tuple(
            (
                replace(
                    entry,
                    planned_stops=self.stops,
                )
                if entry.vehicle.driver_id == self.driver_id
                else entry
            )
            for entry in state.entries
        )

        return replace(
            state,
            entries=entries,
        )

    def payload(self) -> dict[str, object]:
        return {
            "strategy_id": self.strategy_id,
            "driver_id": self.driver_id,
            "stops": [
                {
                    "pit_lap": stop.pit_lap,
                    "tyre_set_id": stop.tyre_set_id,
                }
                for stop in self.stops
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class CounterfactualStrategyResult:
    strategy: CounterfactualStrategy
    simulation: MonteCarloResult

    def __post_init__(self) -> None:
        entry = self.simulation.initial_state.entry_for(self.strategy.driver_id)

        if entry.planned_stops != self.strategy.stops:
            raise RaceSimulationError("Counterfactual initial strategy mismatch.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "strategy": self.strategy.fingerprint(),
                "simulation": self.simulation.fingerprint(),
            }
        )


@dataclass(frozen=True, slots=True)
class CounterfactualTrialDifference:
    trial_index: int
    position_gain: int
    time_gain_seconds: float | None
    baseline_finished: bool
    alternative_finished: bool

    def __post_init__(self) -> None:
        validate_integer(
            "trial_index",
            self.trial_index,
        )

        if type(self.position_gain) is not int:
            raise RaceSimulationError("Position gain must be an integer.")

        if type(self.baseline_finished) is not bool or type(self.alternative_finished) is not bool:
            raise RaceSimulationError("Invalid counterfactual finish status.")

        both_finished = self.baseline_finished and self.alternative_finished

        if both_finished != (self.time_gain_seconds is not None):
            raise RaceSimulationError("Race-time comparison requires two finishers.")

        if self.time_gain_seconds is not None:
            validate_finite_number(
                "time_gain_seconds",
                self.time_gain_seconds,
            )

    def payload(self) -> dict[str, object]:
        return {
            "trial_index": self.trial_index,
            "position_gain": self.position_gain,
            "time_gain_seconds": self.time_gain_seconds,
            "baseline_finished": self.baseline_finished,
            "alternative_finished": self.alternative_finished,
        }


@dataclass(frozen=True, slots=True)
class CounterfactualComparison:
    baseline: CounterfactualStrategyResult
    alternative: CounterfactualStrategyResult

    def __post_init__(self) -> None:
        if self.baseline.strategy.driver_id != self.alternative.strategy.driver_id:
            raise RaceSimulationError("Counterfactual driver mismatch.")

        if self.baseline.strategy.strategy_id == self.alternative.strategy.strategy_id:
            raise RaceSimulationError("Counterfactual strategies must be distinct.")

        baseline = self.baseline.simulation
        alternative = self.alternative.simulation

        if baseline.configuration != alternative.configuration:
            raise RaceSimulationError("Counterfactual configuration mismatch.")

        expected_state = self.alternative.strategy.apply(baseline.initial_state)

        if alternative.initial_state != expected_state:
            raise RaceSimulationError("Counterfactual states differ beyond target strategy.")

        for first, second in zip(
            baseline.trials,
            alternative.trials,
            strict=True,
        ):
            if first.seed != second.seed or first.schedule != second.schedule:
                raise RaceSimulationError("Counterfactual common-event pairing mismatch.")

    @property
    def driver_id(self) -> str:
        return self.baseline.strategy.driver_id

    @property
    def differences(
        self,
    ) -> tuple[CounterfactualTrialDifference, ...]:
        baseline = driver_outcome_distribution(
            self.baseline.simulation,
            self.driver_id,
        )

        alternative = driver_outcome_distribution(
            self.alternative.simulation,
            self.driver_id,
        )

        return tuple(
            CounterfactualTrialDifference(
                trial_index=first.trial_index,
                position_gain=first.position - second.position,
                time_gain_seconds=(
                    first.elapsed_time_seconds - second.elapsed_time_seconds
                    if first.finished and second.finished
                    else None
                ),
                baseline_finished=first.finished,
                alternative_finished=second.finished,
            )
            for first, second in zip(
                baseline.outcomes,
                alternative.outcomes,
                strict=True,
            )
        )

    @property
    def position_gain_statistics(
        self,
    ) -> SimulationSampleStatistics:
        return SimulationSampleStatistics(
            tuple(float(item.position_gain) for item in self.differences)
        )

    @property
    def expected_position_gain(self) -> float:
        return self.position_gain_statistics.mean

    @property
    def time_gain_statistics(
        self,
    ) -> SimulationSampleStatistics | None:
        times = tuple(
            item.time_gain_seconds
            for item in self.differences
            if item.time_gain_seconds is not None
        )

        if not times:
            return None

        return SimulationSampleStatistics(times)

    @property
    def improvement_probability(self) -> float:
        differences = self.differences

        return sum(item.position_gain > 0 for item in differences) / len(differences)

    @property
    def deterioration_probability(self) -> float:
        differences = self.differences

        return sum(item.position_gain < 0 for item in differences) / len(differences)

    @property
    def unchanged_position_probability(self) -> float:
        differences = self.differences

        return sum(item.position_gain == 0 for item in differences) / len(differences)

    @property
    def finish_probability_gain(self) -> float:
        differences = self.differences

        return fsum(
            int(item.alternative_finished) - int(item.baseline_finished) for item in differences
        ) / len(differences)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        times = self.time_gain_statistics

        return {
            "baseline": self.baseline.strategy.strategy_id,
            "alternative": self.alternative.strategy.strategy_id,
            "driver_id": self.driver_id,
            "expected_position_gain": self.expected_position_gain,
            "improvement_probability": self.improvement_probability,
            "deterioration_probability": (self.deterioration_probability),
            "unchanged_position_probability": (self.unchanged_position_probability),
            "finish_probability_gain": (self.finish_probability_gain),
            "position_gain_statistics": (self.position_gain_statistics.payload()),
            "time_gain_statistics": (times.payload() if times is not None else None),
            "differences": [item.payload() for item in self.differences],
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "baseline_result": self.baseline.fingerprint(),
                "alternative_result": self.alternative.fingerprint(),
                "comparison": self.payload(),
            }
        )


@dataclass(frozen=True, slots=True)
class CounterfactualResult:
    initial_state: VehicleSimulationState
    configuration: MonteCarloConfig
    strategies: tuple[CounterfactualStrategyResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.strategies, tuple):
            raise RaceSimulationError("Counterfactual results must be immutable.")

        if len(self.strategies) < 2:
            raise RaceSimulationError("At least two counterfactual strategies required.")

        identities = tuple(item.strategy.strategy_id for item in self.strategies)

        if len(identities) != len(set(identities)):
            raise RaceSimulationError("Duplicate counterfactual strategy identities.")

        validate_workload(
            self.initial_state,
            self.configuration,
            alternatives=len(self.strategies),
        )

        for item in self.strategies:
            if item.simulation.configuration != self.configuration:
                raise RaceSimulationError("Counterfactual result configuration mismatch.")

            if item.simulation.initial_state != item.strategy.apply(self.initial_state):
                raise RaceSimulationError("Counterfactual initial state mismatch.")

        for alternative in self.strategies[1:]:
            CounterfactualComparison(
                self.strategies[0],
                alternative,
            )

    def strategy_for(
        self,
        strategy_id: str,
    ) -> CounterfactualStrategyResult:
        for item in self.strategies:
            if item.strategy.strategy_id == strategy_id:
                return item

        raise RaceSimulationError("Unknown counterfactual strategy.")

    def compare(
        self,
        baseline_id: str,
        alternative_id: str,
    ) -> CounterfactualComparison:
        return CounterfactualComparison(
            self.strategy_for(baseline_id),
            self.strategy_for(alternative_id),
        )

    @property
    def expected_position_ranking(
        self,
    ) -> tuple[CounterfactualStrategyResult, ...]:
        return tuple(
            sorted(
                self.strategies,
                key=lambda item: (
                    driver_outcome_distribution(
                        item.simulation,
                        item.strategy.driver_id,
                    ).expected_position,
                    item.strategy.strategy_id,
                ),
            )
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "initial_state": self.initial_state.fingerprint(),
                "configuration": self.configuration.fingerprint(),
                "strategies": [item.fingerprint() for item in self.strategies],
                "deployment_authorized": False,
            }
        )


class CounterfactualSimulator:
    """Compare initial strategies against shared stochastic events."""

    def __init__(
        self,
        runner: SimulationRunner,
        event_generator: SimulationEventGenerator | None = None,
        configuration: MonteCarloConfig | None = None,
        *,
        maximum_alternatives: int = 20,
    ) -> None:
        validate_integer(
            "maximum_alternatives",
            maximum_alternatives,
            minimum=2,
        )

        if not callable(runner):
            raise RaceSimulationError("Invalid counterfactual runner.")

        self.runner = runner

        self.event_generator = event_generator or SimulationEventGenerator()

        self.configuration = configuration or MonteCarloConfig()

        self.maximum_alternatives = maximum_alternatives

    def run(
        self,
        initial_state: VehicleSimulationState,
        strategies: tuple[CounterfactualStrategy, ...],
    ) -> CounterfactualResult:
        if not isinstance(strategies, tuple):
            raise RaceSimulationError("Counterfactual strategies must be immutable.")

        if not 2 <= len(strategies) <= self.maximum_alternatives:
            raise RaceSimulationError("Invalid counterfactual strategy count.")

        if initial_state.race.race_finished:
            raise RaceSimulationError("Cannot compare strategies after race completion.")

        if len({strategy.strategy_id for strategy in strategies}) != len(strategies):
            raise RaceSimulationError("Duplicate counterfactual strategies.")

        if len({strategy.driver_id for strategy in strategies}) != 1:
            raise RaceSimulationError("Counterfactual strategies require one target driver.")

        validate_workload(
            initial_state,
            self.configuration,
            alternatives=len(strategies),
        )

        states = tuple(strategy.apply(initial_state) for strategy in strategies)

        driver_ids = tuple(driver.driver_id for driver in initial_state.race.running_drivers)

        scheduled_laps = initial_state.race.configuration.scheduled_laps

        trial_collections: list[list[MonteCarloTrial]] = [[] for _ in strategies]

        for index in range(self.configuration.trials):
            seed = derive_trial_seed(
                self.configuration.seed,
                index,
            )

            schedule = self.event_generator.generate(
                scheduled_laps,
                driver_ids,
                seed=seed,
            )

            for state, collection in zip(
                states,
                trial_collections,
                strict=True,
            ):
                result = self.runner(
                    state,
                    schedule,
                )

                collection.append(
                    MonteCarloTrial(
                        trial_index=index,
                        seed=seed,
                        schedule=schedule,
                        result=result,
                    )
                )

        results = tuple(
            CounterfactualStrategyResult(
                strategy=strategy,
                simulation=MonteCarloResult(
                    initial_state=state,
                    configuration=self.configuration,
                    trials=tuple(collection),
                ),
            )
            for strategy, state, collection in zip(
                strategies,
                states,
                trial_collections,
                strict=True,
            )
        )

        return CounterfactualResult(
            initial_state=initial_state,
            configuration=self.configuration,
            strategies=results,
        )
