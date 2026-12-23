"""Complete deterministic remaining-race strategy time evaluation."""

from dataclasses import dataclass
from math import fsum

from f1_rsai.modeling.pit_lap_pace import (
    PitLapPaceEngine,
    PitLapPaceEstimate,
)
from f1_rsai.modeling.pit_loss_contract import PitLossRequest
from f1_rsai.modeling.pit_loss_model import (
    PitLossEstimate,
    PitLossModel,
)
from f1_rsai.modeling.pit_race_time_contract import PitRaceTimeError
from f1_rsai.modeling.pit_strategy_constraints import PitStrategyConstraints
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
    PitTrackCondition,
)
from f1_rsai.modeling.pit_strategy_feasibility import (
    PitStrategyFeasibility,
    PitStrategyFeasibilityEvaluator,
)
from f1_rsai.modeling.pit_strategy_stints import build_strategy_stints
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


def validate_synthetic_anchor_age(
    physical_age_laps: int | None,
) -> None:
    """Validate explicit synthetic-anchor authorization."""

    if physical_age_laps is not None and (
        type(physical_age_laps) is not int or physical_age_laps < 0
    ):
        raise PitRaceTimeError("Invalid synthetic anchor physical age.")


def anchor_age_matches(
    anchor_age_laps: int,
    physical_age_laps: int,
    synthetic_age_laps: int | None,
) -> bool:
    """Validate observed or explicitly normalized synthetic ages."""

    if synthetic_age_laps is None:
        return anchor_age_laps == physical_age_laps

    return synthetic_age_laps == physical_age_laps and anchor_age_laps == max(1, synthetic_age_laps)


@dataclass(frozen=True, slots=True)
class PitRaceTimeResult:
    """Auditable complete remaining-race time forecast."""

    plan: PitStrategyPlan
    feasibility: PitStrategyFeasibility
    laps: tuple[PitLapPaceEstimate, ...]
    pit_losses: tuple[PitLossEstimate, ...]
    synthetic_anchor_physical_age_laps: int | None = None

    def __post_init__(self) -> None:
        validate_synthetic_anchor_age(self.synthetic_anchor_physical_age_laps)

        if self.feasibility.plan != self.plan:
            raise PitRaceTimeError("Feasibility plan mismatch.")

        self.feasibility.require_feasible()

        if not isinstance(self.laps, tuple):
            raise PitRaceTimeError("Lap forecasts must be a tuple.")

        if not isinstance(self.pit_losses, tuple):
            raise PitRaceTimeError("Pit losses must be a tuple.")

        race = self.plan.race_state

        if (
            self.synthetic_anchor_physical_age_laps is not None
            and self.synthetic_anchor_physical_age_laps != race.current_tyre.age_laps
        ):
            raise PitRaceTimeError("Forecast anchor age mismatch.")

        if race.track_condition is not PitTrackCondition.GREEN:
            raise PitRaceTimeError("Race-time result requires a green-flag race state.")

        for loss in self.pit_losses:
            if loss.request.condition is not PitTrackCondition.GREEN:
                raise PitRaceTimeError("Non-green pit loss in green-flag forecast.")

            if loss.request.additional_delay_seconds != 0.0:
                raise PitRaceTimeError("Unexpected additional pit delay.")

        expected_laps = tuple(
            range(
                race.completed_laps + 1,
                race.scheduled_laps + 1,
            )
        )

        if tuple(lap.race_lap for lap in self.laps) != expected_laps:
            raise PitRaceTimeError("Incomplete or unordered lap forecasts.")

        if tuple(loss.request.race_lap for loss in self.pit_losses) != tuple(
            stop.pit_lap for stop in self.plan.stops
        ):
            raise PitRaceTimeError("Pit-loss schedule mismatch.")

        if any(loss.request.circuit_id != race.circuit_id for loss in self.pit_losses):
            raise PitRaceTimeError("Pit-loss circuit mismatch.")

        index = 0

        for stint in build_strategy_stints(self.plan):
            for offset in range(stint.lap_count):
                lap = self.laps[index]

                if lap.tyre_set_id != stint.tyre.set_id:
                    raise PitRaceTimeError("Forecast tyre-set mismatch.")

                if lap.compound is not stint.tyre.compound:
                    raise PitRaceTimeError("Forecast compound mismatch.")

                expected_age = stint.tyre.age_laps + offset + 1

                if lap.tyre_age_laps != expected_age:
                    raise PitRaceTimeError("Forecast tyre-age mismatch.")

                if lap.anchor.driver_id != race.driver_id:
                    raise PitRaceTimeError("Forecast driver mismatch.")

                if lap.anchor.circuit_id != race.circuit_id:
                    raise PitRaceTimeError("Forecast circuit mismatch.")

                if lap.anchor.race_lap != race.completed_laps:
                    raise PitRaceTimeError("Forecast anchor lap mismatch.")

                if not anchor_age_matches(
                    lap.anchor.tyre_age_laps,
                    race.current_tyre.age_laps,
                    self.synthetic_anchor_physical_age_laps,
                ):
                    raise PitRaceTimeError("Forecast anchor age mismatch.")

                if lap.anchor_prediction.request.compound is not race.current_tyre.compound:
                    raise PitRaceTimeError("Forecast anchor compound mismatch.")

                index += 1

        if self.laps:
            first = self.laps[0]

            for lap in self.laps:
                if lap.anchor != first.anchor:
                    raise PitRaceTimeError("Mixed pace anchors.")

                if lap.configuration != first.configuration:
                    raise PitRaceTimeError("Mixed pace configurations.")

                if lap.anchor_prediction != first.anchor_prediction:
                    raise PitRaceTimeError("Mixed anchor predictions.")

                if lap.offsets != first.offsets:
                    raise PitRaceTimeError("Mixed compound offset models.")

        if self.pit_losses:
            first_loss = self.pit_losses[0]

            for loss in self.pit_losses:
                if loss.circuit_profile != first_loss.circuit_profile:
                    raise PitRaceTimeError("Mixed pit-loss profiles.")

                if loss.configuration != first_loss.configuration:
                    raise PitRaceTimeError("Mixed pit-loss configurations.")

        validate_finite_number(
            "remaining_race_time_seconds",
            self.remaining_race_time_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "pit_only_lower_seconds",
            self.pit_only_lower_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "pit_only_upper_seconds",
            self.pit_only_upper_seconds,
            minimum=self.remaining_race_time_seconds,
        )

    @property
    def driving_time_seconds(self) -> float:
        return fsum(lap.lap_time_seconds for lap in self.laps)

    @property
    def total_pit_loss_seconds(self) -> float:
        return fsum(loss.loss_seconds for loss in self.pit_losses)

    @property
    def remaining_race_time_seconds(self) -> float:
        return self.driving_time_seconds + self.total_pit_loss_seconds

    @property
    def pit_only_lower_seconds(self) -> float:
        return self.driving_time_seconds + fsum(loss.lower_loss_seconds for loss in self.pit_losses)

    @property
    def pit_only_upper_seconds(self) -> float:
        return self.driving_time_seconds + fsum(loss.upper_loss_seconds for loss in self.pit_losses)

    @property
    def future_pit_stops(self) -> int:
        return len(self.pit_losses)

    @property
    def future_laps(self) -> int:
        return len(self.laps)

    @property
    def synthetic_anchor(self) -> bool:
        return self.synthetic_anchor_physical_age_laps is not None

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "plan_fingerprint": self.plan.fingerprint(),
            "feasibility_fingerprint": (self.feasibility.fingerprint()),
            "lap_fingerprints": [lap.fingerprint() for lap in self.laps],
            "pit_loss_fingerprints": [loss.fingerprint() for loss in self.pit_losses],
            "future_laps": self.future_laps,
            "future_pit_stops": self.future_pit_stops,
            "driving_time_seconds": self.driving_time_seconds,
            "total_pit_loss_seconds": self.total_pit_loss_seconds,
            "remaining_race_time_seconds": (self.remaining_race_time_seconds),
            "pit_only_lower_seconds": self.pit_only_lower_seconds,
            "pit_only_upper_seconds": self.pit_only_upper_seconds,
            "full_race_uncertainty_available": False,
            "coverage_calibrated": False,
            "traffic_modeled": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

        if self.synthetic_anchor:
            payload.update(
                {
                    "anchor_kind": "synthetic_model_reference",
                    "synthetic_anchor_physical_age_laps": (self.synthetic_anchor_physical_age_laps),
                    "observed_anchor": False,
                }
            )

        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitRaceTimeEvaluator:
    """Evaluate feasible strategies using tyre pace and pit-loss models."""

    def __init__(
        self,
        pace: PitLapPaceEngine,
        pit_loss: PitLossModel,
        *,
        constraints: PitStrategyConstraints | None = None,
        synthetic_anchor_physical_age_laps: int | None = None,
    ) -> None:
        validate_synthetic_anchor_age(synthetic_anchor_physical_age_laps)

        self.synthetic_anchor_physical_age_laps = synthetic_anchor_physical_age_laps

        if pace.anchor.circuit_id != pit_loss.circuit_profile.circuit_id:
            raise PitRaceTimeError("Pace and pit-loss circuit mismatch.")

        self.pace = pace
        self.pit_loss = pit_loss
        self.feasibility = PitStrategyFeasibilityEvaluator(constraints)

    def evaluate(
        self,
        plan: PitStrategyPlan,
        *,
        condition: PitTrackCondition = PitTrackCondition.GREEN,
    ) -> PitRaceTimeResult:
        race = plan.race_state
        anchor = self.pace.anchor

        if (
            condition is not PitTrackCondition.GREEN
            or race.track_condition is not PitTrackCondition.GREEN
        ):
            raise PitRaceTimeError(
                "Complete race-time forecasting currently requires " "green-flag conditions."
            )

        if race.driver_id != anchor.driver_id:
            raise PitRaceTimeError("Strategy driver mismatch.")

        if race.circuit_id != anchor.circuit_id:
            raise PitRaceTimeError("Strategy circuit mismatch.")

        if race.completed_laps != anchor.race_lap:
            raise PitRaceTimeError("Strategy anchor lap mismatch.")

        if not anchor_age_matches(
            anchor.tyre_age_laps,
            race.current_tyre.age_laps,
            self.synthetic_anchor_physical_age_laps,
        ):
            raise PitRaceTimeError("Strategy anchor tyre age mismatch.")

        if race.current_tyre.compound is not self.pace.anchor_compound:
            raise PitRaceTimeError("Strategy anchor compound mismatch.")

        feasibility = self.feasibility.evaluate(plan)
        feasibility.require_feasible()

        laps: list[PitLapPaceEstimate] = []

        for stint in build_strategy_stints(plan):
            for offset in range(stint.lap_count):
                laps.append(
                    self.pace.predict(
                        race_lap=stint.start_lap + offset,
                        tyre=stint.tyre,
                        tyre_age_laps=(stint.tyre.age_laps + offset + 1),
                    )
                )

        pit_losses = tuple(
            self.pit_loss.predict(
                PitLossRequest(
                    circuit_id=race.circuit_id,
                    race_lap=stop.pit_lap,
                    condition=condition,
                )
            )
            for stop in plan.stops
        )

        return PitRaceTimeResult(
            plan=plan,
            feasibility=feasibility,
            laps=tuple(laps),
            pit_losses=pit_losses,
            synthetic_anchor_physical_age_laps=(self.synthetic_anchor_physical_age_laps),
        )
