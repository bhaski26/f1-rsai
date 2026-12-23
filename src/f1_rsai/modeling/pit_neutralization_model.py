"""Condition-dependent pit strategy forecasting."""

from dataclasses import dataclass, replace
from math import fsum, isclose

from f1_rsai.modeling.pit_loss_contract import PitLossRequest
from f1_rsai.modeling.pit_loss_model import (
    PitLossEstimate,
    PitLossModel,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionScenario,
    PitNeutralizationConfig,
    PitNeutralizationError,
)
from f1_rsai.modeling.pit_race_time import (
    PitRaceTimeEvaluator,
    PitRaceTimeResult,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitNeutralizedLap:
    race_lap: int
    condition: PitTrackCondition
    baseline_driving_seconds: float
    driving_time_multiplier: float
    pit_loss: PitLossEstimate | None = None

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_finite_number(
            "baseline_driving_seconds",
            self.baseline_driving_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "driving_time_multiplier",
            self.driving_time_multiplier,
            minimum=1.0,
        )

        if self.baseline_driving_seconds <= 0:
            raise PitNeutralizationError("Baseline driving time must be positive.")

        if not isinstance(self.condition, PitTrackCondition):
            raise PitNeutralizationError("Invalid lap condition.")

        if self.condition not in (
            PitTrackCondition.GREEN,
            PitTrackCondition.YELLOW,
            PitTrackCondition.SAFETY_CAR,
            PitTrackCondition.VIRTUAL_SAFETY_CAR,
        ):
            raise PitNeutralizationError("Unsupported lap condition.")

        if self.condition == PitTrackCondition.GREEN and self.driving_time_multiplier != 1.0:
            raise PitNeutralizationError("Green-flag multiplier must equal one.")

        if self.pit_loss is not None:
            if self.pit_loss.request.race_lap != self.race_lap:
                raise PitNeutralizationError("Pit-loss estimate uses the wrong race lap.")

            if self.pit_loss.request.condition != self.condition:
                raise PitNeutralizationError("Pit-loss estimate uses the wrong condition.")

            if self.pit_loss.request.additional_delay_seconds != 0:
                raise PitNeutralizationError("Unexpected additional pit delay.")

        validate_finite_number(
            "adjusted_driving_seconds",
            self.adjusted_driving_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "total_time_seconds",
            self.total_time_seconds,
            minimum=0.0,
        )

        if self.total_time_seconds <= 0:
            raise PitNeutralizationError("Adjusted lap time must be positive.")

    @property
    def adjusted_driving_seconds(self) -> float:
        return self.baseline_driving_seconds * self.driving_time_multiplier

    @property
    def neutralization_delay_seconds(self) -> float:
        return self.adjusted_driving_seconds - self.baseline_driving_seconds

    @property
    def pit_loss_seconds(self) -> float:
        return 0.0 if self.pit_loss is None else self.pit_loss.loss_seconds

    @property
    def total_time_seconds(self) -> float:
        return fsum(
            (
                self.adjusted_driving_seconds,
                self.pit_loss_seconds,
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "condition": self.condition.value,
            "baseline_driving_seconds": self.baseline_driving_seconds,
            "driving_time_multiplier": self.driving_time_multiplier,
            "adjusted_driving_seconds": self.adjusted_driving_seconds,
            "neutralization_delay_seconds": (self.neutralization_delay_seconds),
            "pit_loss_seconds": self.pit_loss_seconds,
            "pit_loss_fingerprint": (
                None if self.pit_loss is None else self.pit_loss.fingerprint()
            ),
            "total_time_seconds": self.total_time_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitNeutralizationForecast:
    plan: PitStrategyPlan
    baseline: PitRaceTimeResult
    scenario: PitConditionScenario
    configuration: PitNeutralizationConfig
    laps: tuple[PitNeutralizedLap, ...]

    def __post_init__(self) -> None:
        if self.plan.race_state != self.scenario.race_state:
            raise PitNeutralizationError("Scenario does not match the strategy race state.")

        expected_baseline_plan = replace(
            self.plan,
            race_state=replace(
                self.plan.race_state,
                track_condition=PitTrackCondition.GREEN,
            ),
        )

        if self.baseline.plan != expected_baseline_plan:
            raise PitNeutralizationError("Green reference forecast does not match the strategy.")

        if not isinstance(self.laps, tuple):
            raise PitNeutralizationError("Forecast laps must be a tuple.")

        if len(self.laps) != len(self.baseline.laps):
            raise PitNeutralizationError("Forecast does not cover the baseline horizon.")

        baseline_losses = {loss.request.race_lap: loss for loss in self.baseline.pit_losses}

        for adjusted, baseline in zip(
            self.laps,
            self.baseline.laps,
            strict=True,
        ):
            if adjusted.race_lap != baseline.race_lap:
                raise PitNeutralizationError("Forecast lap ordering is invalid.")

            if adjusted.baseline_driving_seconds != baseline.lap_time_seconds:
                raise PitNeutralizationError("Baseline driving time was modified.")

            condition = self.scenario.condition_at(adjusted.race_lap)

            if adjusted.condition != condition:
                raise PitNeutralizationError("Forecast condition does not match the scenario.")

            if adjusted.driving_time_multiplier != self.configuration.multiplier_for(condition):
                raise PitNeutralizationError("Forecast multiplier does not match configuration.")

            baseline_loss = baseline_losses.get(adjusted.race_lap)

            if (adjusted.pit_loss is None) != (baseline_loss is None):
                raise PitNeutralizationError("Forecast pit losses do not match planned stops.")

            if adjusted.pit_loss is not None and baseline_loss is not None:
                if (
                    adjusted.pit_loss.circuit_profile != baseline_loss.circuit_profile
                    or adjusted.pit_loss.configuration != baseline_loss.configuration
                ):
                    raise PitNeutralizationError("Pit-loss model provenance changed.")

                if adjusted.pit_loss.request.circuit_id != self.plan.race_state.circuit_id:
                    raise PitNeutralizationError("Pit-loss circuit does not match the strategy.")

        expected = fsum(
            (
                self.baseline.remaining_race_time_seconds,
                self.total_neutralization_delay_seconds,
                -self.pit_loss_saving_seconds,
            )
        )

        if not isclose(
            self.remaining_race_time_seconds,
            expected,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise PitNeutralizationError("Neutralization forecast accounting is inconsistent.")

    @property
    def total_neutralization_delay_seconds(self) -> float:
        return fsum(lap.neutralization_delay_seconds for lap in self.laps)

    @property
    def total_pit_loss_seconds(self) -> float:
        return fsum(lap.pit_loss_seconds for lap in self.laps)

    @property
    def pit_loss_saving_seconds(self) -> float:
        return self.baseline.total_pit_loss_seconds - self.total_pit_loss_seconds

    @property
    def remaining_race_time_seconds(self) -> float:
        return fsum(lap.total_time_seconds for lap in self.laps)

    @property
    def neutralized_pit_stops(self) -> int:
        return sum(
            lap.pit_loss is not None and lap.condition != PitTrackCondition.GREEN
            for lap in self.laps
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "plan_fingerprint": self.plan.fingerprint(),
            "baseline_fingerprint": self.baseline.fingerprint(),
            "scenario_fingerprint": self.scenario.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "laps": [lap.payload() for lap in self.laps],
            "total_neutralization_delay_seconds": (self.total_neutralization_delay_seconds),
            "total_pit_loss_seconds": self.total_pit_loss_seconds,
            "pit_loss_saving_seconds": self.pit_loss_saving_seconds,
            "remaining_race_time_seconds": (self.remaining_race_time_seconds),
            "neutralized_pit_stops": self.neutralized_pit_stops,
            "field_compression_modeled": False,
            "condition_specific_tyre_wear_modeled": False,
            "condition_specific_fuel_burn_modeled": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitNeutralizationForecaster:
    """Transform a green reference into an explicit condition scenario."""

    def __init__(
        self,
        evaluator: PitRaceTimeEvaluator,
        pit_loss: PitLossModel,
        configuration: PitNeutralizationConfig | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.pit_loss = pit_loss
        self.configuration = (
            configuration if configuration is not None else PitNeutralizationConfig()
        )

    def evaluate(
        self,
        plan: PitStrategyPlan,
        scenario: PitConditionScenario,
    ) -> PitNeutralizationForecast:
        if plan.race_state != scenario.race_state:
            raise PitNeutralizationError("Scenario does not match the strategy race state.")

        green_plan = replace(
            plan,
            race_state=replace(
                plan.race_state,
                track_condition=PitTrackCondition.GREEN,
            ),
        )

        baseline = self.evaluator.evaluate(green_plan)

        return self.adjust(
            plan,
            baseline,
            scenario,
        )

    def adjust(
        self,
        plan: PitStrategyPlan,
        baseline: PitRaceTimeResult,
        scenario: PitConditionScenario,
    ) -> PitNeutralizationForecast:
        if plan.race_state != scenario.race_state:
            raise PitNeutralizationError("Scenario does not match the strategy race state.")

        stop_laps = {stop.pit_lap for stop in plan.stops}

        laps: list[PitNeutralizedLap] = []

        for baseline_lap in baseline.laps:
            race_lap = baseline_lap.race_lap

            condition = scenario.condition_at(race_lap)

            loss = (
                self.pit_loss.predict(
                    PitLossRequest(
                        circuit_id=plan.race_state.circuit_id,
                        race_lap=race_lap,
                        condition=condition,
                    )
                )
                if race_lap in stop_laps
                else None
            )

            laps.append(
                PitNeutralizedLap(
                    race_lap=race_lap,
                    condition=condition,
                    baseline_driving_seconds=(baseline_lap.lap_time_seconds),
                    driving_time_multiplier=(self.configuration.multiplier_for(condition)),
                    pit_loss=loss,
                )
            )

        return PitNeutralizationForecast(
            plan=plan,
            baseline=baseline,
            scenario=scenario,
            configuration=self.configuration,
            laps=tuple(laps),
        )
