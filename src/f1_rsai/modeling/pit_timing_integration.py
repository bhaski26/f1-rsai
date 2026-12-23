"""Integrate race-time forecasts with pit-stop timing comparisons."""

from dataclasses import dataclass
from math import isclose

from f1_rsai.modeling.pit_race_time import PitRaceTimeResult
from f1_rsai.modeling.pit_stop_timing import (
    PitStopTimingAnalyzer,
    PitStopTimingError,
    PitStopTimingResult,
    PitTimingLap,
    PitTimingScenario,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitTimingAdjustment:
    """Explicit additional losses for a future race lap."""

    race_lap: int
    warmup_loss_seconds: float = 0.0
    traffic_loss_seconds: float = 0.0

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_finite_number(
            "warmup_loss_seconds",
            self.warmup_loss_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "traffic_loss_seconds",
            self.traffic_loss_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "warmup_loss_seconds": self.warmup_loss_seconds,
            "traffic_loss_seconds": self.traffic_loss_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitRaceTimingAdapter:
    """Convert a validated single-stop forecast into a timing scenario."""

    def build(
        self,
        forecast: PitRaceTimeResult,
        *,
        end_lap: int | None = None,
        adjustments: tuple[PitTimingAdjustment, ...] = (),
    ) -> PitTimingScenario:
        if forecast.future_pit_stops != 1:
            raise PitStopTimingError("Timing comparison requires exactly one future stop.")

        if not forecast.laps:
            raise PitStopTimingError("Forecast has no future laps.")

        if not isinstance(adjustments, tuple):
            raise PitStopTimingError("Adjustments must be a tuple.")

        if any(not isinstance(item, PitTimingAdjustment) for item in adjustments):
            raise PitStopTimingError("Invalid timing adjustment.")

        start_lap = forecast.laps[0].race_lap
        final_lap = forecast.laps[-1].race_lap
        pit_lap = forecast.plan.stops[0].pit_lap

        if end_lap is None:
            end_lap = final_lap

        validate_integer(
            "end_lap",
            end_lap,
            minimum=start_lap,
        )

        if end_lap > final_lap:
            raise PitStopTimingError("Comparison horizon exceeds forecast.")

        if end_lap <= pit_lap:
            raise PitStopTimingError("Comparison requires a post-stop lap.")

        adjustment_map: dict[int, PitTimingAdjustment] = {}

        for adjustment in adjustments:
            lap = adjustment.race_lap

            if lap in adjustment_map:
                raise PitStopTimingError("Duplicate timing adjustment.")

            if not start_lap <= lap <= end_lap:
                raise PitStopTimingError("Adjustment outside comparison horizon.")

            if lap <= pit_lap and adjustment.warmup_loss_seconds != 0.0:
                raise PitStopTimingError("Warm-up loss precedes tyre installation.")

            adjustment_map[lap] = adjustment

        loss_map = {loss.request.race_lap: loss.loss_seconds for loss in forecast.pit_losses}

        laps: list[PitTimingLap] = []

        for forecast_lap in forecast.laps:
            race_lap = forecast_lap.race_lap

            if race_lap > end_lap:
                break

            lap_adjustment: PitTimingAdjustment | None = adjustment_map.get(race_lap)

            laps.append(
                PitTimingLap(
                    race_lap=race_lap,
                    driving_time_seconds=forecast_lap.lap_time_seconds,
                    pit_loss_seconds=loss_map.get(race_lap, 0.0),
                    warmup_loss_seconds=(
                        0.0 if lap_adjustment is None else lap_adjustment.warmup_loss_seconds
                    ),
                    traffic_loss_seconds=(
                        0.0 if lap_adjustment is None else lap_adjustment.traffic_loss_seconds
                    ),
                )
            )

        scenario = PitTimingScenario(
            strategy_fingerprint=forecast.fingerprint(),
            pit_lap=pit_lap,
            laps=tuple(laps),
        )

        if (
            end_lap == final_lap
            and not adjustments
            and not isclose(
                scenario.total_time_seconds,
                forecast.remaining_race_time_seconds,
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
        ):
            raise PitStopTimingError("Race-time accounting mismatch.")

        return scenario


class PitIntegratedTimingAnalyzer:
    """Compare stopping times using consistent forecast evidence."""

    def __init__(
        self,
        *,
        tolerance_seconds: float = 0.1,
    ) -> None:
        self.adapter = PitRaceTimingAdapter()

        self.analyzer = PitStopTimingAnalyzer(
            tolerance_seconds=tolerance_seconds,
        )

    @staticmethod
    def _validate_forecasts(
        earlier: PitRaceTimeResult,
        later: PitRaceTimeResult,
    ) -> None:
        if earlier.plan.race_state != later.plan.race_state:
            raise PitStopTimingError("Race-state mismatch.")

        if earlier.plan.inventory != later.plan.inventory:
            raise PitStopTimingError("Tyre inventory mismatch.")

        if earlier.feasibility.constraints != later.feasibility.constraints:
            raise PitStopTimingError("Strategy constraints mismatch.")

        if earlier.future_pit_stops != 1 or later.future_pit_stops != 1:
            raise PitStopTimingError("Both forecasts must contain exactly one future stop.")

        if earlier.plan.stops[0].tyre_set_id != later.plan.stops[0].tyre_set_id:
            raise PitStopTimingError("Timing comparison requires the same replacement tyre set.")

        if not earlier.laps or not later.laps:
            raise PitStopTimingError("Missing forecast laps.")

        baseline = earlier.laps[0]
        scenario = later.laps[0]

        if baseline.anchor != scenario.anchor:
            raise PitStopTimingError("Pace anchor mismatch.")

        if baseline.configuration != scenario.configuration:
            raise PitStopTimingError("Pace configuration mismatch.")

        if baseline.anchor_prediction != scenario.anchor_prediction:
            raise PitStopTimingError("Tyre inference provenance mismatch.")

        if baseline.offsets != scenario.offsets:
            raise PitStopTimingError("Compound offset provenance mismatch.")

        earlier_loss = earlier.pit_losses[0]
        later_loss = later.pit_losses[0]

        if earlier_loss.circuit_profile != later_loss.circuit_profile:
            raise PitStopTimingError("Pit-loss profile mismatch.")

        if earlier_loss.configuration != later_loss.configuration:
            raise PitStopTimingError("Pit-loss configuration mismatch.")

    def compare(
        self,
        earlier: PitRaceTimeResult,
        later: PitRaceTimeResult,
        *,
        end_lap: int | None = None,
        earlier_adjustments: tuple[PitTimingAdjustment, ...] = (),
        later_adjustments: tuple[PitTimingAdjustment, ...] = (),
    ) -> PitStopTimingResult:
        self._validate_forecasts(earlier, later)

        earlier_scenario = self.adapter.build(
            earlier,
            end_lap=end_lap,
            adjustments=earlier_adjustments,
        )

        later_scenario = self.adapter.build(
            later,
            end_lap=end_lap,
            adjustments=later_adjustments,
        )

        return self.analyzer.compare(
            earlier_scenario,
            later_scenario,
        )
