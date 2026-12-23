"""Traffic-aware comparison of earlier and later pit strategies."""

from dataclasses import dataclass
from math import fsum, isclose

from f1_rsai.modeling.pit_stop_timing import (
    PitTimingPreference,
)
from f1_rsai.modeling.pit_traffic_contract import (
    PitTrafficError,
)
from f1_rsai.modeling.pit_traffic_integration import (
    PitTrafficForecast,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitTrafficTimingResult:
    """Compare two strategies under the same traffic assumptions."""

    earlier: PitTrafficForecast
    later: PitTrafficForecast
    end_lap: int
    tolerance_seconds: float = 0.1

    def __post_init__(self) -> None:
        validate_finite_number(
            "tolerance_seconds",
            self.tolerance_seconds,
            minimum=0.0,
        )

        validate_integer(
            "end_lap",
            self.end_lap,
            minimum=1,
        )

        first = self.earlier.baseline
        second = self.later.baseline

        if first.plan.race_state != second.plan.race_state:
            raise PitTrafficError("Strategies must share the same race state.")

        if first.plan.inventory != second.plan.inventory:
            raise PitTrafficError("Strategies must share the same tyre inventory.")

        if first.feasibility.constraints != second.feasibility.constraints:
            raise PitTrafficError("Strategies must share the same constraints.")

        if self.earlier.context != self.later.context:
            raise PitTrafficError("Strategies must share the same traffic context.")

        if self.earlier.configuration != self.later.configuration:
            raise PitTrafficError("Strategies must share the same traffic configuration.")

        if first.future_pit_stops != 1 or second.future_pit_stops != 1:
            raise PitTrafficError("Pit timing comparison requires exactly one stop per strategy.")

        if not first.laps or not second.laps:
            raise PitTrafficError("Pit timing comparison requires future laps.")

        first_stop = first.plan.stops[0]
        second_stop = second.plan.stops[0]

        if first_stop.pit_lap >= second_stop.pit_lap:
            raise PitTrafficError("Earlier strategy must stop before the later strategy.")

        if first_stop.tyre_set_id != second_stop.tyre_set_id:
            raise PitTrafficError("Pit timing comparison requires the same replacement set.")

        if (
            first.plan.allow_remounting != second.plan.allow_remounting
            or first.plan.maximum_remount_age_laps != second.plan.maximum_remount_age_laps
        ):
            raise PitTrafficError("Strategies must share the same remounting policy.")

        first_anchor = first.laps[0]
        second_anchor = second.laps[0]

        if (
            first_anchor.anchor != second_anchor.anchor
            or first_anchor.configuration != second_anchor.configuration
            or first_anchor.anchor_prediction != second_anchor.anchor_prediction
            or first_anchor.offsets != second_anchor.offsets
        ):
            raise PitTrafficError("Strategies must share the same pace model provenance.")

        first_loss = first.pit_losses[0]
        second_loss = second.pit_losses[0]

        if (
            first_loss.circuit_profile != second_loss.circuit_profile
            or first_loss.configuration != second_loss.configuration
        ):
            raise PitTrafficError("Strategies must share the same pit-loss model.")

        if not (second_stop.pit_lap < self.end_lap <= first.plan.race_state.scheduled_laps):
            raise PitTrafficError("Comparison horizon must extend beyond both pit stops.")

        if not isclose(
            self.earlier_advantage_seconds,
            fsum(
                (
                    self.driving_advantage_seconds,
                    self.pit_loss_advantage_seconds,
                    self.traffic_advantage_seconds,
                )
            ),
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise PitTrafficError("Traffic timing decomposition is inconsistent.")

    @property
    def earlier_pit_lap(self) -> int:
        return self.earlier.baseline.plan.stops[0].pit_lap

    @property
    def later_pit_lap(self) -> int:
        return self.later.baseline.plan.stops[0].pit_lap

    @property
    def earlier_time_seconds(self) -> float:
        return fsum(
            lap.total_time_seconds for lap in self.earlier.laps if lap.race_lap <= self.end_lap
        )

    @property
    def later_time_seconds(self) -> float:
        return fsum(
            lap.total_time_seconds for lap in self.later.laps if lap.race_lap <= self.end_lap
        )

    @property
    def earlier_advantage_seconds(self) -> float:
        return self.later_time_seconds - self.earlier_time_seconds

    @property
    def later_advantage_seconds(self) -> float:
        return -self.earlier_advantage_seconds

    @property
    def driving_advantage_seconds(self) -> float:
        return fsum(
            lap.driving_time_seconds for lap in self.later.laps if lap.race_lap <= self.end_lap
        ) - fsum(
            lap.driving_time_seconds for lap in self.earlier.laps if lap.race_lap <= self.end_lap
        )

    @property
    def pit_loss_advantage_seconds(self) -> float:
        return fsum(
            lap.pit_loss_seconds for lap in self.later.laps if lap.race_lap <= self.end_lap
        ) - fsum(lap.pit_loss_seconds for lap in self.earlier.laps if lap.race_lap <= self.end_lap)

    @property
    def traffic_advantage_seconds(self) -> float:
        return fsum(
            lap.traffic_loss_seconds for lap in self.later.laps if lap.race_lap <= self.end_lap
        ) - fsum(
            lap.traffic_loss_seconds for lap in self.earlier.laps if lap.race_lap <= self.end_lap
        )

    @property
    def clean_air_advantage_seconds(self) -> float:
        return fsum(
            (
                self.driving_advantage_seconds,
                self.pit_loss_advantage_seconds,
            )
        )

    @property
    def preference(self) -> PitTimingPreference:
        advantage = self.earlier_advantage_seconds
        threshold = self.tolerance_seconds + 1e-12

        if advantage > threshold:
            return PitTimingPreference.EARLIER_STOP

        if advantage < -threshold:
            return PitTimingPreference.LATER_STOP

        return PitTimingPreference.NEUTRAL

    @property
    def traffic_reverses_preference(self) -> bool:
        baseline = self.clean_air_advantage_seconds
        adjusted = self.earlier_advantage_seconds
        threshold = self.tolerance_seconds + 1e-12

        return (baseline > threshold and adjusted < -threshold) or (
            baseline < -threshold and adjusted > threshold
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "earlier_fingerprint": self.earlier.fingerprint(),
            "later_fingerprint": self.later.fingerprint(),
            "earlier_pit_lap": self.earlier_pit_lap,
            "later_pit_lap": self.later_pit_lap,
            "end_lap": self.end_lap,
            "tolerance_seconds": self.tolerance_seconds,
            "earlier_time_seconds": self.earlier_time_seconds,
            "later_time_seconds": self.later_time_seconds,
            "earlier_advantage_seconds": (self.earlier_advantage_seconds),
            "driving_advantage_seconds": (self.driving_advantage_seconds),
            "pit_loss_advantage_seconds": (self.pit_loss_advantage_seconds),
            "traffic_advantage_seconds": (self.traffic_advantage_seconds),
            "clean_air_advantage_seconds": (self.clean_air_advantage_seconds),
            "preference": self.preference.value,
            "traffic_reverses_preference": (self.traffic_reverses_preference),
            "historically_validated": False,
            "position_gain_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitTrafficTimingAnalyzer:
    """Compare earlier and later stops including traffic penalties."""

    def __init__(
        self,
        *,
        tolerance_seconds: float = 0.1,
    ) -> None:
        validate_finite_number(
            "tolerance_seconds",
            tolerance_seconds,
            minimum=0.0,
        )

        self.tolerance_seconds = tolerance_seconds

    def compare(
        self,
        earlier: PitTrafficForecast,
        later: PitTrafficForecast,
        *,
        end_lap: int | None = None,
    ) -> PitTrafficTimingResult:
        horizon = earlier.baseline.plan.race_state.scheduled_laps if end_lap is None else end_lap

        return PitTrafficTimingResult(
            earlier=earlier,
            later=later,
            end_lap=horizon,
            tolerance_seconds=self.tolerance_seconds,
        )
