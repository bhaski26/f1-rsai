"""Conditional Monte Carlo branching, paired outcomes and deterministic integrity."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.race_counterfactual import CounterfactualStrategy
from f1_rsai.modeling.race_fitted_engine_factory import FittedRaceEngineFactory
from f1_rsai.modeling.race_fitted_strategy_factory import FittedRaceStrategyFactory
from f1_rsai.modeling.race_mid_race_scenarios import (
    MidRaceCheckpoint,
    MidRaceScenarioConfig,
    conditional_schedule,
    verify_timed_history,
)
from f1_rsai.modeling.race_monte_carlo import (
    MonteCarloConfig,
    derive_trial_seed,
    validate_workload,
)
from f1_rsai.modeling.race_outcome_distribution import SimulationSampleStatistics
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
    require_identifier,
)
from f1_rsai.modeling.race_timed_contract import (
    TimedClassificationEntry,
    TimedRaceResult,
    TimedRaceSchedule,
    TimedRaceState,
)
from f1_rsai.modeling.race_timed_simulation import TimedRaceEngine
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_integer,
)

MID_RACE_MONTE_CARLO_VERSION = "1.0.0"


def engine_fingerprint(
    engine: TimedRaceEngine,
    model_fingerprint: str,
) -> str:
    """Bind exposed engine settings and the supplied model/policy identity.

    For opaque providers the caller must supply an identity covering their code
    and fitted artifacts. This is not a signature or external authenticity proof.
    """

    validate_digest(
        "model_fingerprint",
        model_fingerprint,
    )

    event_engine = engine.event_engine

    vehicle = event_engine.vehicle_engine

    pit = vehicle.pit_loss_model

    weather = event_engine.weather_configuration

    return degradation_fingerprint(
        {
            "version": MID_RACE_MONTE_CARLO_VERSION,
            "model_fingerprint": model_fingerprint,
            "vehicle_configuration": (vehicle.vehicle_model.configuration.fingerprint()),
            "traffic_configuration": (vehicle.traffic_model.configuration.fingerprint()),
            "pit_profile": (pit.circuit_profile.fingerprint()),
            "pit_configuration": (pit.configuration.fingerprint()),
            "condition_configuration": (event_engine.configuration.fingerprint()),
            "strategy_configuration": (engine.configuration.fingerprint()),
            "weather_configuration": (None if weather is None else weather.fingerprint()),
        }
    )


@dataclass(frozen=True, slots=True)
class MidRaceAlternative:
    """A branch's initial remaining pit plan, subject to later adaptive reviews."""

    alternative_id: str
    strategy: CounterfactualStrategy | None = None

    def __post_init__(self) -> None:
        require_identifier(
            "alternative_id",
            self.alternative_id,
        )

        if self.strategy is not None and self.strategy.strategy_id != self.alternative_id:
            raise RaceSimulationError("Alternative strategy identity mismatch.")

    def apply(
        self,
        state: TimedRaceState,
    ) -> TimedRaceState:
        if self.strategy is None:
            return state

        if state.winner_id is not None:
            raise RaceSimulationError("Cannot revise plans after the chequered flag.")

        # TimedRaceState validates that the already launched lap retains its
        # committed pit stop, while the existing strategy validates inventory.

        return replace(
            state,
            vehicle=self.strategy.apply(state.vehicle),
        )

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "alternative_id": self.alternative_id,
                "strategy": (None if self.strategy is None else self.strategy.fingerprint()),
            }
        )


def validate_alternatives(
    alternatives: tuple[MidRaceAlternative, ...],
) -> None:
    if not isinstance(alternatives, tuple) or not alternatives:
        raise RaceSimulationError("A nonempty immutable alternative collection is required.")

    if any(not isinstance(item, MidRaceAlternative) for item in alternatives):
        raise RaceSimulationError("Invalid Monte Carlo alternative.")

    identities = tuple(item.alternative_id for item in alternatives)

    if len(identities) != len(set(identities)):
        raise RaceSimulationError("Duplicate Monte Carlo alternative.")

    if alternatives[0].strategy is not None:
        raise RaceSimulationError("First alternative must preserve the observed strategy.")


@dataclass(frozen=True, slots=True)
class MidRaceTrial:
    trial_index: int
    seed: int
    schedule: TimedRaceSchedule
    branches: tuple[TimedRaceResult, ...]

    def __post_init__(self) -> None:
        validate_integer(
            "trial_index",
            self.trial_index,
        )

        validate_integer(
            "seed",
            self.seed,
        )

        if not isinstance(self.branches, tuple) or not self.branches:
            raise RaceSimulationError("Missing immutable trial branches.")

        for branch in self.branches:
            if not branch.race_finished:
                raise RaceSimulationError("Mid-race Monte Carlo branch is incomplete.")

            if branch.schedule != self.schedule:
                raise RaceSimulationError("Common-event branch schedule mismatch.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "trial_index": self.trial_index,
                "seed": self.seed,
                "schedule": self.schedule.fingerprint(),
                "branches": [branch.fingerprint() for branch in self.branches],
            }
        )


@dataclass(frozen=True, slots=True)
class MidRaceDriverDistribution:
    driver_id: str
    outcomes: tuple[TimedClassificationEntry, ...]
    pit_stops: tuple[int, ...]

    def __post_init__(self) -> None:
        require_identifier(
            "driver_id",
            self.driver_id,
        )

        if (
            not isinstance(self.outcomes, tuple)
            or not self.outcomes
            or not isinstance(self.pit_stops, tuple)
            or len(self.outcomes) != len(self.pit_stops)
        ):
            raise RaceSimulationError("Invalid mid-race outcome collection.")

        for outcome, stops in zip(
            self.outcomes,
            self.pit_stops,
            strict=True,
        ):
            if outcome.driver_id != self.driver_id:
                raise RaceSimulationError("Mid-race distribution driver mismatch.")

            if outcome.status == SimulationDriverStatus.RUNNING:
                raise RaceSimulationError("Mid-race outcome must be terminal.")

            validate_integer(
                "pit_stops",
                stops,
            )

    @property
    def trial_count(self) -> int:
        return len(self.outcomes)

    @property
    def position_statistics(self) -> SimulationSampleStatistics:
        return SimulationSampleStatistics(tuple(float(item.position) for item in self.outcomes))

    @property
    def expected_position(self) -> float:
        return self.position_statistics.mean

    @property
    def finish_probability(self) -> float:
        return (
            sum(item.status == SimulationDriverStatus.FINISHED for item in self.outcomes)
            / self.trial_count
        )

    @property
    def retirement_probability(self) -> float:
        return 1.0 - self.finish_probability

    @property
    def classification_probability(self) -> float:
        return sum(item.classified for item in self.outcomes) / self.trial_count

    @property
    def win_probability(self) -> float:
        return self.top_k_probability(1)

    def top_k_probability(
        self,
        positions: int,
    ) -> float:
        validate_integer(
            "positions",
            positions,
            minimum=1,
        )

        return (
            sum(
                item.classified
                and item.status == SimulationDriverStatus.FINISHED
                and item.position <= positions
                for item in self.outcomes
            )
            / self.trial_count
        )

    @property
    def laps_down_statistics(self) -> SimulationSampleStatistics:
        return SimulationSampleStatistics(tuple(float(item.laps_down) for item in self.outcomes))

    @property
    def full_distance_time_statistics(
        self,
    ) -> SimulationSampleStatistics | None:
        values = tuple(
            item.elapsed_time_seconds
            for item in self.outcomes
            if item.status == SimulationDriverStatus.FINISHED and item.laps_down == 0
        )

        return SimulationSampleStatistics(values) if values else None

    @property
    def pit_stop_statistics(self) -> SimulationSampleStatistics:
        return SimulationSampleStatistics(tuple(float(value) for value in self.pit_stops))


@dataclass(frozen=True, slots=True)
class MidRaceComparison:
    baseline_id: str
    alternative_id: str
    driver_id: str
    position_gains: tuple[int, ...]
    time_gains_seconds: tuple[float | None, ...]

    @property
    def position_gain_statistics(
        self,
    ) -> SimulationSampleStatistics:
        return SimulationSampleStatistics(tuple(float(value) for value in self.position_gains))

    @property
    def improvement_probability(self) -> float:
        return sum(value > 0 for value in self.position_gains) / len(self.position_gains)

    @property
    def deterioration_probability(self) -> float:
        return sum(value < 0 for value in self.position_gains) / len(self.position_gains)

    @property
    def time_gain_statistics(
        self,
    ) -> SimulationSampleStatistics | None:
        values = tuple(value for value in self.time_gains_seconds if value is not None)

        return SimulationSampleStatistics(values) if values else None


@dataclass(frozen=True, slots=True)
class MidRaceMonteCarloResult:
    checkpoint: MidRaceCheckpoint
    configuration: MonteCarloConfig
    scenario_configuration: MidRaceScenarioConfig
    model_fingerprint: str
    engine_fingerprint: str
    alternatives: tuple[MidRaceAlternative, ...]
    trials: tuple[MidRaceTrial, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        validate_digest(
            "engine_fingerprint",
            self.engine_fingerprint,
        )

        validate_alternatives(self.alternatives)

        validate_workload(
            self.checkpoint.state.vehicle,
            self.configuration,
            alternatives=len(self.alternatives),
        )

        if not isinstance(self.trials, tuple) or len(self.trials) != self.configuration.trials:
            raise RaceSimulationError("Incomplete immutable Monte Carlo trials.")

        expected_states = tuple(
            alternative.apply(self.checkpoint.state) for alternative in self.alternatives
        )

        for index, trial in enumerate(self.trials):
            seed = derive_trial_seed(
                self.configuration.seed,
                index,
            )

            if trial.trial_index != index or trial.seed != seed:
                raise RaceSimulationError("Mid-race trial index or seed mismatch.")

            if trial.schedule != conditional_schedule(
                self.checkpoint,
                self.scenario_configuration,
                seed,
            ):
                raise RaceSimulationError("Mid-race trial scenario cannot be reproduced.")

            if len(trial.branches) != len(expected_states):
                raise RaceSimulationError("Missing Monte Carlo alternatives.")

            for branch, expected in zip(
                trial.branches,
                expected_states,
                strict=True,
            ):
                if branch.initial_state != expected:
                    raise RaceSimulationError("Monte Carlo branch origin mismatch.")

    @property
    def trial_count(self) -> int:
        return len(self.trials)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def alternative_index(
        self,
        alternative_id: str,
    ) -> int:
        for index, item in enumerate(self.alternatives):
            if item.alternative_id == alternative_id:
                return index

        raise RaceSimulationError("Unknown Monte Carlo alternative.")

    def distribution_for(
        self,
        alternative_id: str,
        driver_id: str,
    ) -> MidRaceDriverDistribution:
        index = self.alternative_index(alternative_id)

        self.checkpoint.state.vehicle.race.driver_for(driver_id)

        outcomes = []
        stops = []

        for trial in self.trials:
            result = trial.branches[index]

            outcomes.append(
                next(item for item in result.classification if item.driver_id == driver_id)
            )

            entry = result.final_state.vehicle.entry_for(driver_id)

            stops.append(len(entry.executed_stops))

        return MidRaceDriverDistribution(
            driver_id,
            tuple(outcomes),
            tuple(stops),
        )

    def compare(
        self,
        baseline_id: str,
        alternative_id: str,
        driver_id: str,
    ) -> MidRaceComparison:
        if baseline_id == alternative_id:
            raise RaceSimulationError("Comparison requires distinct alternatives.")

        first = self.distribution_for(
            baseline_id,
            driver_id,
        )

        second = self.distribution_for(
            alternative_id,
            driver_id,
        )

        pairs = tuple(
            zip(
                first.outcomes,
                second.outcomes,
                strict=True,
            )
        )

        return MidRaceComparison(
            baseline_id,
            alternative_id,
            driver_id,
            tuple(a.position - b.position for a, b in pairs),
            tuple(
                (
                    a.elapsed_time_seconds - b.elapsed_time_seconds
                    if (
                        a.status == b.status == SimulationDriverStatus.FINISHED
                        and a.completed_laps == b.completed_laps
                    )
                    else None
                )
                for a, b in pairs
            ),
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": MID_RACE_MONTE_CARLO_VERSION,
            "checkpoint": (self.checkpoint.fingerprint()),
            "configuration": (self.configuration.fingerprint()),
            "scenario_configuration": (self.scenario_configuration.fingerprint()),
            "model_fingerprint": self.model_fingerprint,
            "engine_fingerprint": self.engine_fingerprint,
            "alternatives": [item.fingerprint() for item in self.alternatives],
            "trials": [trial.fingerprint() for trial in self.trials],
            "provenance_scope": ("conditional_simulation_from_supplied_snapshot"),
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class MidRaceMonteCarloSimulator:
    """Run paired conditional futures without mutating the observed race."""

    def __init__(
        self,
        engine: TimedRaceEngine,
        model_fingerprint: str,
        configuration: MonteCarloConfig | None = None,
        scenario_configuration: MidRaceScenarioConfig | None = None,
    ) -> None:
        self.engine = engine

        self.model_fingerprint = model_fingerprint

        self.configuration = configuration or MonteCarloConfig()

        self.scenario_configuration = scenario_configuration or MidRaceScenarioConfig()

        self.engine_fingerprint = engine_fingerprint(
            engine,
            model_fingerprint,
        )

    @classmethod
    def from_factory(
        cls,
        factory: FittedRaceEngineFactory | FittedRaceStrategyFactory,
        configuration: MonteCarloConfig | None = None,
        scenario_configuration: MidRaceScenarioConfig | None = None,
    ) -> "MidRaceMonteCarloSimulator":
        return cls(
            factory.timed_engine(),
            factory.fingerprint(),
            configuration,
            scenario_configuration,
        )

    def _verify_engine(self) -> None:
        if self.engine_fingerprint != engine_fingerprint(
            self.engine,
            self.model_fingerprint,
        ):
            raise RaceSimulationError("Monte Carlo engine configuration changed.")

    def run(
        self,
        checkpoint: MidRaceCheckpoint,
        alternatives: tuple[MidRaceAlternative, ...] = (MidRaceAlternative("baseline"),),
    ) -> MidRaceMonteCarloResult:
        self._verify_engine()

        validate_alternatives(alternatives)

        validate_workload(
            checkpoint.state.vehicle,
            self.configuration,
            alternatives=len(alternatives),
        )

        verify_timed_history(
            self.engine,
            checkpoint.history,
        )

        states = tuple(item.apply(checkpoint.state) for item in alternatives)

        trials = []

        for index in range(self.configuration.trials):
            seed = derive_trial_seed(
                self.configuration.seed,
                index,
            )

            schedule = conditional_schedule(
                checkpoint,
                self.scenario_configuration,
                seed,
            )

            trials.append(
                MidRaceTrial(
                    index,
                    seed,
                    schedule,
                    tuple(
                        self.engine.run(
                            state,
                            schedule,
                        )
                        for state in states
                    ),
                )
            )

        self._verify_engine()

        return MidRaceMonteCarloResult(
            checkpoint,
            self.configuration,
            self.scenario_configuration,
            self.model_fingerprint,
            self.engine_fingerprint,
            alternatives,
            tuple(trials),
        )

    def verify(
        self,
        result: MidRaceMonteCarloResult,
        *,
        expected_fingerprint: str | None = None,
    ) -> None:
        """Verify provenance and recompute all observed and counterfactual transitions."""

        self._verify_engine()

        if expected_fingerprint is not None:
            validate_digest(
                "expected_fingerprint",
                expected_fingerprint,
            )

            if expected_fingerprint != result.fingerprint():
                raise RaceSimulationError("Monte Carlo result fingerprint mismatch.")

        if (
            result.model_fingerprint != self.model_fingerprint
            or result.engine_fingerprint != self.engine_fingerprint
            or result.configuration != self.configuration
            or result.scenario_configuration != self.scenario_configuration
        ):
            raise RaceSimulationError("Monte Carlo provenance mismatch.")

        # Reconstruct the immutable result contract to repeat structural checks.
        replace(result)

        verify_timed_history(
            self.engine,
            result.checkpoint.history,
        )

        for trial in result.trials:
            for branch in trial.branches:
                verify_timed_history(
                    self.engine,
                    branch,
                )

        self._verify_engine()
