"""Explicit normalization of physical tyre age for fitted strategy anchors."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class FittedStrategyAnchorAge:
    """Separate physical tyre age from the fitted reference age."""

    physical_age_laps: int

    def __post_init__(self) -> None:
        validate_integer(
            "physical_age_laps",
            self.physical_age_laps,
            minimum=0,
        )

    @property
    def reference_age_laps(self) -> int:
        return max(1, self.physical_age_laps)

    @property
    def normalization_applied(self) -> bool:
        return self.physical_age_laps != self.reference_age_laps

    @property
    def observed_anchor(self) -> bool:
        return False

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "physical_age_laps": self.physical_age_laps,
            "reference_age_laps": self.reference_age_laps,
            "normalization_applied": (self.normalization_applied),
            "anchor_kind": "synthetic_model_reference",
            "normalization_policy": "minimum_reference_age_one",
            "observed_anchor": False,
            "historically_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def normalize_fitted_anchor_age(
    physical_age_laps: int,
) -> FittedStrategyAnchorAge:
    """Normalize reference age without modifying physical tyre state."""

    return FittedStrategyAnchorAge(physical_age_laps=physical_age_laps)
