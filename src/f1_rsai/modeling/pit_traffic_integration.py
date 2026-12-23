"""Sequential traffic adjustment of existing pit strategy forecasts."""

from dataclasses import dataclass
from math import fsum, isclose

from f1_rsai.modeling.pit_race_time import PitRaceTimeResult
from f1_rsai.modeling.pit_traffic_contract import (
    PitTrafficConfig,
    PitTrafficContext,
    PitTrafficError,
    PitTrafficExposure,
)
from f1_rsai.modeling.pit_traffic_model import (
    PitTrafficEstimate,
    PitTrafficGap,
    PitTrafficModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitTrafficLap:
    race_lap: int
    start_time_seconds: float
    driving_time_seconds: float
    pit_loss_seconds: float
    traffic: PitTrafficEstimate
    rejoin_gap: PitTrafficGap | None = None

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=2,
        )

        validate_finite_number(
            "start_time_seconds",
            self.start_time_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "driving_time_seconds",
            self.driving_time_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "pit_loss_seconds",
            self.pit_loss_seconds,
        )

        if self.driving_time_seconds <= 0:
            raise PitTrafficError("Driving time must be positive.")

        if self.total_time_seconds <= 0:
            raise PitTrafficError("Adjusted lap time must be positive.")

        if self.traffic.gap.race_lap != self.race_lap - 1:
            raise PitTrafficError("Traffic exposure must use the preceding timing boundary.")

        if not isclose(
            self.traffic.gap.passage_time_seconds,
            self.start_time_seconds,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise PitTrafficError("Traffic estimate does not match the lap start time.")

        if self.rejoin_gap is not None:
            if self.rejoin_gap.context != self.traffic.gap.context:
                raise PitTrafficError("Rejoin gap uses a different traffic context.")

            if self.rejoin_gap.race_lap != self.race_lap:
                raise PitTrafficError("Rejoin gap uses the wrong race lap.")

            if not isclose(
                self.rejoin_gap.passage_time_seconds,
                self.end_time_seconds,
                rel_tol=1e-10,
                abs_tol=1e-10,
            ):
                raise PitTrafficError("Rejoin gap does not match the adjusted passage time.")

    @property
    def traffic_loss_seconds(self) -> float:
        return self.traffic.loss_seconds

    @property
    def total_time_seconds(self) -> float:
        return fsum(
            (
                self.driving_time_seconds,
                self.pit_loss_seconds,
                self.traffic_loss_seconds,
            )
        )

    @property
    def end_time_seconds(self) -> float:
        return self.start_time_seconds + self.total_time_seconds

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "start_time_seconds": self.start_time_seconds,
            "driving_time_seconds": self.driving_time_seconds,
            "pit_loss_seconds": self.pit_loss_seconds,
            "traffic_fingerprint": self.traffic.fingerprint(),
            "traffic_loss_seconds": self.traffic_loss_seconds,
            "total_time_seconds": self.total_time_seconds,
            "end_time_seconds": self.end_time_seconds,
            "rejoin_gap_fingerprint": (
                None if self.rejoin_gap is None else self.rejoin_gap.fingerprint()
            ),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitTrafficForecast:
    baseline: PitRaceTimeResult
    context: PitTrafficContext
    configuration: PitTrafficConfig
    laps: tuple[PitTrafficLap, ...]

    def __post_init__(self) -> None:
        state = self.baseline.plan.race_state

        if (
            self.context.driver_id != state.driver_id
            or self.context.circuit_id != state.circuit_id
            or self.context.completed_laps != state.completed_laps
        ):
            raise PitTrafficError("Traffic context does not match the race state.")

        if not isinstance(self.laps, tuple):
            raise PitTrafficError("Traffic forecast laps must be a tuple.")

        if len(self.laps) != len(self.baseline.laps):
            raise PitTrafficError("Traffic forecast does not cover the baseline horizon.")

        if len(self.laps) > self.configuration.maximum_forecast_laps:
            raise PitTrafficError("Traffic forecast exceeds the configured horizon.")

        losses = {
            estimate.request.race_lap: estimate.loss_seconds
            for estimate in self.baseline.pit_losses
        }

        elapsed = self.context.elapsed_time_seconds

        for adjusted, baseline in zip(
            self.laps,
            self.baseline.laps,
            strict=True,
        ):
            if adjusted.race_lap != baseline.race_lap:
                raise PitTrafficError("Traffic forecast lap ordering is invalid.")

            if adjusted.traffic.gap.context != self.context:
                raise PitTrafficError("Traffic forecast context changed between laps.")

            if adjusted.traffic.configuration != self.configuration:
                raise PitTrafficError("Traffic configuration changed between laps.")

            if not isclose(
                adjusted.start_time_seconds,
                elapsed,
                rel_tol=1e-10,
                abs_tol=1e-10,
            ):
                raise PitTrafficError("Traffic forecast timing is discontinuous.")

            if adjusted.driving_time_seconds != baseline.lap_time_seconds:
                raise PitTrafficError("Baseline driving time was modified.")

            if adjusted.pit_loss_seconds != losses.get(
                adjusted.race_lap,
                0.0,
            ):
                raise PitTrafficError("Baseline pit loss was modified.")

            if (adjusted.rejoin_gap is not None) != (adjusted.race_lap in losses):
                raise PitTrafficError("Rejoin estimates must match the planned pit stops.")

            elapsed = adjusted.end_time_seconds

        if not isclose(
            self.remaining_race_time_seconds,
            (self.baseline.remaining_race_time_seconds + self.total_traffic_loss_seconds),
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise PitTrafficError("Traffic-adjusted race-time accounting is inconsistent.")

    @property
    def total_traffic_loss_seconds(self) -> float:
        return fsum(lap.traffic_loss_seconds for lap in self.laps)

    @property
    def remaining_race_time_seconds(self) -> float:
        return fsum(lap.total_time_seconds for lap in self.laps)

    @property
    def clean_air_laps(self) -> int:
        return sum(lap.traffic.exposure == PitTrafficExposure.CLEAN_AIR for lap in self.laps)

    @property
    def traffic_exposed_laps(self) -> int:
        return len(self.laps) - self.clean_air_laps

    @property
    def rejoin_gaps(self) -> tuple[PitTrafficGap, ...]:
        return tuple(lap.rejoin_gap for lap in self.laps if lap.rejoin_gap is not None)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "baseline_fingerprint": self.baseline.fingerprint(),
            "context_fingerprint": self.context.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "laps": [lap.payload() for lap in self.laps],
            "total_traffic_loss_seconds": (self.total_traffic_loss_seconds),
            "remaining_race_time_seconds": (self.remaining_race_time_seconds),
            "clean_air_laps": self.clean_air_laps,
            "traffic_exposed_laps": self.traffic_exposed_laps,
            "historically_validated": False,
            "physical_pit_exit_verified": False,
            "opponent_interaction_modeled": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitTrafficForecaster:
    """Apply traffic losses sequentially without mutating baseline forecasts."""

    def __init__(
        self,
        configuration: PitTrafficConfig | None = None,
    ) -> None:
        self.model = PitTrafficModel(configuration)

    def evaluate(
        self,
        baseline: PitRaceTimeResult,
        context: PitTrafficContext,
    ) -> PitTrafficForecast:
        state = baseline.plan.race_state

        if (
            context.driver_id != state.driver_id
            or context.circuit_id != state.circuit_id
            or context.completed_laps != state.completed_laps
        ):
            raise PitTrafficError("Traffic context does not match the race state.")

        if len(baseline.laps) > self.model.configuration.maximum_forecast_laps:
            raise PitTrafficError("Traffic forecast exceeds the configured horizon.")

        for opponent in context.opponents:
            if opponent.last_lap < state.scheduled_laps:
                raise PitTrafficError("Opponent forecast does not cover the race horizon.")

        losses = {
            estimate.request.race_lap: estimate.loss_seconds for estimate in baseline.pit_losses
        }

        elapsed = context.elapsed_time_seconds
        laps: list[PitTrafficLap] = []

        for baseline_lap in baseline.laps:
            race_lap = baseline_lap.race_lap

            gap = PitTrafficGap(
                context=context,
                race_lap=race_lap - 1,
                passage_time_seconds=elapsed,
            )

            traffic = self.model.predict(gap)
            pit_loss = losses.get(race_lap, 0.0)

            end_time = elapsed + fsum(
                (
                    baseline_lap.lap_time_seconds,
                    pit_loss,
                    traffic.loss_seconds,
                )
            )

            rejoin = (
                PitTrafficGap(
                    context=context,
                    race_lap=race_lap,
                    passage_time_seconds=end_time,
                )
                if race_lap in losses
                else None
            )

            adjusted = PitTrafficLap(
                race_lap=race_lap,
                start_time_seconds=elapsed,
                driving_time_seconds=baseline_lap.lap_time_seconds,
                pit_loss_seconds=pit_loss,
                traffic=traffic,
                rejoin_gap=rejoin,
            )

            laps.append(adjusted)
            elapsed = adjusted.end_time_seconds

        return PitTrafficForecast(
            baseline=baseline,
            context=context,
            configuration=self.model.configuration,
            laps=tuple(laps),
        )
