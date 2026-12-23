"""Validate current forecast anchors against observed race snapshots."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateError,
    PitRaceSnapshot,
)
from f1_rsai.modeling.pit_race_time_contract import (
    PitPaceAnchor,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
)

PIT_DYNAMIC_FORECAST_CONTEXT_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class PitDynamicForecastContext:
    """Current observed state and explicitly identified pace evidence."""

    snapshot: PitRaceSnapshot
    anchor: PitPaceAnchor
    source_fingerprint: str
    anchor_condition: PitTrackCondition = PitTrackCondition.GREEN

    def __post_init__(self) -> None:
        validate_digest(
            "source_fingerprint",
            self.source_fingerprint,
        )

        state = self.snapshot.race_state

        if self.snapshot.race_finished:
            raise PitDynamicStateError("Finished races do not require forecast anchors.")

        if self.anchor.driver_id != state.driver_id:
            raise PitDynamicStateError("Forecast anchor driver mismatch.")

        if self.anchor.circuit_id != state.circuit_id:
            raise PitDynamicStateError("Forecast anchor circuit mismatch.")

        if self.anchor.race_lap != state.completed_laps:
            raise PitDynamicStateError("Forecast anchor does not match the current race boundary.")

        if self.anchor.tyre_age_laps != state.current_tyre.age_laps:
            raise PitDynamicStateError("Forecast anchor tyre age mismatch.")

        if self.anchor_condition != PitTrackCondition.GREEN:
            raise PitDynamicStateError(
                "Non-green observed lap times cannot be used directly " "as clean-air pace anchors."
            )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_DYNAMIC_FORECAST_CONTEXT_VERSION,
            "snapshot_fingerprint": (self.snapshot.fingerprint()),
            "anchor": {
                "driver_id": self.anchor.driver_id,
                "circuit_id": self.anchor.circuit_id,
                "race_lap": self.anchor.race_lap,
                "lap_time_seconds": (self.anchor.lap_time_seconds),
                "tyre_age_laps": (self.anchor.tyre_age_laps),
            },
            "anchor_condition": self.anchor_condition.value,
            "source_fingerprint": self.source_fingerprint,
            "pace_observation_independently_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
