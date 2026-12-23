"""Integrate neutralization strategy forecasts with relative field evolution."""

from dataclasses import dataclass
from math import fsum

from f1_rsai.modeling.pit_field_compression import (
    PitFieldSnapshot,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecast,
)
from f1_rsai.modeling.pit_neutralized_field import (
    PitFieldEvolutionConfig,
    PitFieldEvolutionModel,
    PitFieldLapInput,
    PitFieldLapScenario,
    PitFieldTransition,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


@dataclass(frozen=True, slots=True)
class PitOpponentConditionSchedule:
    """Declared opponent lap times under the selected condition scenario."""

    driver_id: str
    laps: tuple[PitFieldLapInput, ...]

    def __post_init__(self) -> None:
        validate_identifier(
            "driver_id",
            self.driver_id,
        )

        if not isinstance(self.laps, tuple):
            raise PitNeutralizationError("Opponent schedule must be a tuple.")

        for lap in self.laps:
            if not isinstance(lap, PitFieldLapInput):
                raise PitNeutralizationError("Invalid opponent lap input.")

            if lap.driver_id != self.driver_id:
                raise PitNeutralizationError("Opponent schedule driver mismatch.")

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "laps": [lap.payload() for lap in self.laps],
            "historically_validated": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitNeutralizedFieldContext:
    """Initial field and exogenous opponent schedules."""

    initial_field: PitFieldSnapshot
    subject_driver_id: str
    opponents: tuple[PitOpponentConditionSchedule, ...]

    def __post_init__(self) -> None:
        validate_identifier(
            "subject_driver_id",
            self.subject_driver_id,
        )

        self.initial_field.gap_for(self.subject_driver_id)

        if not isinstance(self.opponents, tuple):
            raise PitNeutralizationError("Opponent schedules must be a tuple.")

        seen: set[str] = set()

        for opponent in self.opponents:
            if not isinstance(
                opponent,
                PitOpponentConditionSchedule,
            ):
                raise PitNeutralizationError("Invalid opponent schedule.")

            if opponent.driver_id == self.subject_driver_id:
                raise PitNeutralizationError("Subject cannot also be an opponent.")

            if opponent.driver_id in seen:
                raise PitNeutralizationError("Duplicate opponent schedule.")

            seen.add(opponent.driver_id)

        expected = set(self.initial_field.driver_order) - {self.subject_driver_id}

        if seen != expected:
            raise PitNeutralizationError("Opponent schedules do not cover the initial field.")

    def payload(self) -> dict[str, object]:
        return {
            "initial_field_fingerprint": (self.initial_field.fingerprint()),
            "subject_driver_id": self.subject_driver_id,
            "opponents": [
                opponent.payload()
                for opponent in sorted(
                    self.opponents,
                    key=lambda item: item.driver_id,
                )
            ],
            "opponent_strategies_assumed": True,
            "same_lap_field_assumed": True,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def build_field_transitions(
    forecast: PitNeutralizationForecast,
    context: PitNeutralizedFieldContext,
    configuration: PitFieldEvolutionConfig,
) -> tuple[PitFieldTransition, ...]:
    state = forecast.plan.race_state

    if context.subject_driver_id != state.driver_id:
        raise PitNeutralizationError("Field context subject does not match strategy driver.")

    if context.initial_field.race_lap != state.completed_laps:
        raise PitNeutralizationError("Initial field does not match the strategy timing boundary.")

    for opponent in context.opponents:
        if len(opponent.laps) != len(forecast.laps):
            raise PitNeutralizationError("Opponent schedule does not cover the forecast horizon.")

    model = PitFieldEvolutionModel(configuration)

    before = context.initial_field
    previous_condition = state.track_condition

    transitions: list[PitFieldTransition] = []

    for index, subject_lap in enumerate(forecast.laps):
        subject = PitFieldLapInput(
            driver_id=context.subject_driver_id,
            driving_time_seconds=(subject_lap.adjusted_driving_seconds),
            pit_loss_seconds=subject_lap.pit_loss_seconds,
            pitted=subject_lap.pit_loss is not None,
        )

        opponents = tuple(opponent.laps[index] for opponent in context.opponents)

        lap = PitFieldLapScenario(
            race_lap=subject_lap.race_lap,
            condition=subject_lap.condition,
            drivers=(subject, *opponents),
        )

        transition = model.advance(
            before,
            lap,
            previous_condition,
        )

        transitions.append(transition)

        before = transition.after
        previous_condition = lap.condition

    return tuple(transitions)


@dataclass(frozen=True, slots=True)
class PitNeutralizedFieldResult:
    forecast: PitNeutralizationForecast
    context: PitNeutralizedFieldContext
    configuration: PitFieldEvolutionConfig
    transitions: tuple[PitFieldTransition, ...]

    def __post_init__(self) -> None:
        expected = build_field_transitions(
            self.forecast,
            self.context,
            self.configuration,
        )

        if self.transitions != expected:
            raise PitNeutralizationError("Field transitions do not match forecast inputs.")

    @property
    def final_field(self) -> PitFieldSnapshot:
        return self.transitions[-1].after if self.transitions else self.context.initial_field

    @property
    def initial_position(self) -> int:
        return self.context.initial_field.driver_order.index(self.context.subject_driver_id) + 1

    @property
    def final_position(self) -> int:
        return self.final_field.driver_order.index(self.context.subject_driver_id) + 1

    @property
    def projected_position_gain(self) -> int:
        return self.initial_position - self.final_position

    @property
    def final_gap_to_leader_seconds(self) -> float:
        return self.final_field.gap_for(self.context.subject_driver_id)

    @property
    def total_restart_loss_seconds(self) -> float:
        return fsum(transition.restart_loss_seconds for transition in self.transitions)

    @property
    def remaining_race_time_seconds(self) -> float:
        return fsum(
            (
                self.forecast.remaining_race_time_seconds,
                self.total_restart_loss_seconds,
            )
        )

    @property
    def safety_car_compression_steps(self) -> int:
        return sum(
            transition.lap.condition == PitTrackCondition.SAFETY_CAR
            for transition in self.transitions
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "forecast_fingerprint": self.forecast.fingerprint(),
            "context_fingerprint": self.context.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "transitions": [transition.fingerprint() for transition in self.transitions],
            "initial_position": self.initial_position,
            "final_position": self.final_position,
            "projected_position_gain": (self.projected_position_gain),
            "final_gap_to_leader_seconds": (self.final_gap_to_leader_seconds),
            "total_restart_loss_seconds": (self.total_restart_loss_seconds),
            "remaining_race_time_seconds": (self.remaining_race_time_seconds),
            "safety_car_compression_steps": (self.safety_car_compression_steps),
            "absolute_time_compression_applied": False,
            "physical_overtakes_verified": False,
            "reciprocal_traffic_modeled": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitNeutralizedFieldForecaster:
    """Evaluate sequential relative field evolution."""

    def __init__(
        self,
        configuration: PitFieldEvolutionConfig | None = None,
    ) -> None:
        self.configuration = (
            configuration if configuration is not None else PitFieldEvolutionConfig()
        )

    def evaluate(
        self,
        forecast: PitNeutralizationForecast,
        context: PitNeutralizedFieldContext,
    ) -> PitNeutralizedFieldResult:
        return PitNeutralizedFieldResult(
            forecast=forecast,
            context=context,
            configuration=self.configuration,
            transitions=build_field_transitions(
                forecast,
                context,
                self.configuration,
            ),
        )
