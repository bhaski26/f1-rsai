"""Validate synthetic fitted forecast anchors against physical race state."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_dynamic_state import PitRaceSnapshot
from f1_rsai.modeling.race_fitted_pace_anchor import (
    SyntheticFittedPaceAnchor,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


@dataclass(frozen=True, slots=True)
class SyntheticRaceForecastContext:
    """Associate a synthetic fitted anchor with an unchanged snapshot."""

    snapshot: PitRaceSnapshot
    synthetic_anchor: SyntheticFittedPaceAnchor

    def __post_init__(self) -> None:
        state = self.snapshot.race_state
        anchor = self.synthetic_anchor.anchor

        if state.race_finished:
            raise RaceSimulationError("Cannot forecast a completed race.")

        if anchor.driver_id != state.driver_id:
            raise RaceSimulationError("Synthetic anchor driver mismatch.")

        if anchor.circuit_id != state.circuit_id:
            raise RaceSimulationError("Synthetic anchor circuit mismatch.")

        if anchor.race_lap != state.completed_laps:
            raise RaceSimulationError("Synthetic anchor race lap mismatch.")

        if self.synthetic_anchor.age.physical_age_laps != state.current_tyre.age_laps:
            raise RaceSimulationError("Synthetic anchor physical tyre age mismatch.")

        if anchor.tyre_age_laps != max(1, state.current_tyre.age_laps):
            raise RaceSimulationError("Synthetic anchor reference age mismatch.")

    @property
    def physical_age_laps(self) -> int:
        return self.snapshot.race_state.current_tyre.age_laps

    @property
    def reference_age_laps(self) -> int:
        return self.synthetic_anchor.anchor.tyre_age_laps

    @property
    def observed_anchor(self) -> bool:
        return False

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "snapshot_fingerprint": self.snapshot.fingerprint(),
            "synthetic_anchor_fingerprint": (self.synthetic_anchor.fingerprint()),
            "physical_age_laps": self.physical_age_laps,
            "reference_age_laps": self.reference_age_laps,
            "anchor_kind": "synthetic_model_reference",
            "observed_anchor": False,
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
