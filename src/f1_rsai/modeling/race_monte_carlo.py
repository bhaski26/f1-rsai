"""Reproducible Monte Carlo simulation of adaptive race strategies."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

from f1_rsai.modeling.race_adaptive_simulation import (
    AdaptiveSimulationResult,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventGenerator,
    SimulationEventSchedule,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    VehicleSimulationState,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)

SimulationRunner = Callable[
    [VehicleSimulationState, SimulationEventSchedule],
    AdaptiveSimulationResult,
]


class MonteCarloBudgetError(RaceSimulationError):
    """Raised when a simulation exceeds its configured workload."""


@dataclass(frozen=True, slots=True)
class MonteCarloConfig:
    trials: int = 100
    seed: int = 42
    maximum_trials: int = 10000
    maximum_driver_laps: int = 10000000

    def __post_init__(self) -> None:
        validate_integer("trials", self.trials, minimum=1)
        validate_integer("seed", self.seed)
        validate_integer(
            "maximum_trials",
            self.maximum_trials,
            minimum=1,
        )
        validate_integer(
            "maximum_driver_laps",
            self.maximum_driver_laps,
            minimum=1,
        )

        if self.trials > self.maximum_trials:
            raise MonteCarloBudgetError("Monte Carlo trial budget exceeded.")

    def payload(self) -> dict[str, object]:
        return {
            "trials": self.trials,
            "seed": self.seed,
            "maximum_trials": self.maximum_trials,
            "maximum_driver_laps": self.maximum_driver_laps,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def derive_trial_seed(seed: int, trial_index: int) -> int:
    validate_integer("seed", seed)
    validate_integer("trial_index", trial_index)

    material = (f"f1-rsai:monte-carlo:v1:{seed}:{trial_index}").encode()

    return int.from_bytes(
        sha256(material).digest(),
        byteorder="big",
    )


def validate_workload(
    state: VehicleSimulationState,
    configuration: MonteCarloConfig,
    *,
    alternatives: int = 1,
) -> int:
    validate_integer(
        "alternatives",
        alternatives,
        minimum=1,
    )

    driver_laps = sum(
        state.race.configuration.scheduled_laps - driver.completed_laps
        for driver in state.race.running_drivers
    )

    workload = driver_laps * configuration.trials * alternatives

    if workload > configuration.maximum_driver_laps:
        raise MonteCarloBudgetError("Monte Carlo driver-lap budget exceeded.")

    return workload


@dataclass(frozen=True, slots=True)
class MonteCarloTrial:
    trial_index: int
    seed: int
    schedule: SimulationEventSchedule
    result: AdaptiveSimulationResult

    def __post_init__(self) -> None:
        validate_integer(
            "trial_index",
            self.trial_index,
        )
        validate_integer("seed", self.seed)

        if self.result.schedule != self.schedule:
            raise RaceSimulationError("Trial event schedule mismatch.")

        if not self.result.race_finished:
            raise RaceSimulationError("Monte Carlo trial must complete the race.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "trial_index": self.trial_index,
                "seed": self.seed,
                "schedule": self.schedule.fingerprint(),
                "result": self.result.fingerprint(),
            }
        )


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    initial_state: VehicleSimulationState
    configuration: MonteCarloConfig
    trials: tuple[MonteCarloTrial, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.trials, tuple):
            raise RaceSimulationError("Monte Carlo trials must be immutable.")

        validate_workload(
            self.initial_state,
            self.configuration,
        )

        if len(self.trials) != self.configuration.trials:
            raise RaceSimulationError("Incomplete Monte Carlo trial collection.")

        for index, trial in enumerate(self.trials):
            if trial.trial_index != index:
                raise RaceSimulationError("Monte Carlo trial sequence mismatch.")

            if trial.seed != derive_trial_seed(
                self.configuration.seed,
                index,
            ):
                raise RaceSimulationError("Monte Carlo trial seed mismatch.")

            if trial.result.initial_state != self.initial_state:
                raise RaceSimulationError("Monte Carlo initial state mismatch.")

    @property
    def trial_count(self) -> int:
        return len(self.trials)

    @property
    def driver_ids(self) -> tuple[str, ...]:
        return tuple(sorted(driver.driver_id for driver in self.initial_state.race.drivers))

    @property
    def deployment_authorized(self) -> bool:
        return False

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "initial_state": self.initial_state.fingerprint(),
                "configuration": self.configuration.fingerprint(),
                "trials": [trial.fingerprint() for trial in self.trials],
                "deployment_authorized": False,
                "historically_calibrated": False,
            }
        )


class MonteCarloSimulator:
    """Execute complete, reproducible adaptive race trials."""

    def __init__(
        self,
        runner: SimulationRunner,
        event_generator: SimulationEventGenerator | None = None,
        configuration: MonteCarloConfig | None = None,
    ) -> None:
        if not callable(runner):
            raise RaceSimulationError("Invalid Monte Carlo simulation runner.")

        self.runner = runner

        self.event_generator = event_generator or SimulationEventGenerator()

        self.configuration = configuration or MonteCarloConfig()

    def run(
        self,
        initial_state: VehicleSimulationState,
    ) -> MonteCarloResult:
        validate_workload(
            initial_state,
            self.configuration,
        )

        if initial_state.race.race_finished:
            raise RaceSimulationError("Cannot simulate an already completed race.")

        driver_ids = tuple(driver.driver_id for driver in initial_state.race.running_drivers)

        scheduled_laps = initial_state.race.configuration.scheduled_laps

        trials = []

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

            result = self.runner(
                initial_state,
                schedule,
            )

            trials.append(
                MonteCarloTrial(
                    trial_index=index,
                    seed=seed,
                    schedule=schedule,
                    result=result,
                )
            )

        return MonteCarloResult(
            initial_state=initial_state,
            configuration=self.configuration,
            trials=tuple(trials),
        )
