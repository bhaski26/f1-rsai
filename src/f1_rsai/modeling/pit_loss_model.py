"""Condition-aware deterministic pit-lane time-loss estimation."""

from dataclasses import dataclass, replace

from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConfig,
    PitLossError,
    PitLossRequest,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class PitLossEstimate:
    """Reproducible pit-loss estimate with sensitivity bounds."""

    request: PitLossRequest
    circuit_profile: PitLossCircuitProfile
    configuration: PitLossConfig
    components: PitLossComponents
    lower_loss_seconds: float
    upper_loss_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.request, PitLossRequest):
            raise PitLossError("Invalid pit-loss request.")

        if not isinstance(
            self.circuit_profile,
            PitLossCircuitProfile,
        ):
            raise PitLossError("Invalid circuit profile.")

        if not isinstance(self.configuration, PitLossConfig):
            raise PitLossError("Invalid pit-loss configuration.")

        if not isinstance(self.components, PitLossComponents):
            raise PitLossError("Invalid pit-loss components.")

        if self.request.circuit_id != self.circuit_profile.circuit_id:
            raise PitLossError("Circuit profile mismatch.")

        profile = self.circuit_profile.profile_for(self.request.condition)

        expected = replace(
            profile.components,
            delay_seconds=(
                profile.components.delay_seconds + self.request.additional_delay_seconds
            ),
        )

        if self.components != expected:
            raise PitLossError("Pit-loss component mismatch.")

        config = self.configuration

        if self.request.additional_delay_seconds > config.maximum_additional_delay_seconds:
            raise PitLossError("Additional delay exceeds supported domain.")

        if self.components.gross_seconds > config.maximum_gross_seconds:
            raise PitLossError("Gross pit time exceeds supported domain.")

        if abs(self.loss_seconds) > config.maximum_absolute_loss_seconds:
            raise PitLossError("Net pit loss exceeds supported domain.")

        validate_finite_number(
            "lower_loss_seconds",
            self.lower_loss_seconds,
        )
        validate_finite_number(
            "upper_loss_seconds",
            self.upper_loss_seconds,
        )

        radius = profile.uncertainty_radius_seconds

        if self.lower_loss_seconds != self.loss_seconds - radius:
            raise PitLossError("Incorrect lower pit-loss bound.")

        if self.upper_loss_seconds != self.loss_seconds + radius:
            raise PitLossError("Incorrect upper pit-loss bound.")

        if (
            max(
                abs(self.lower_loss_seconds),
                abs(self.upper_loss_seconds),
            )
            > config.maximum_absolute_loss_seconds
        ):
            raise PitLossError("Sensitivity exceeds supported domain.")

    @property
    def loss_seconds(self) -> float:
        return self.components.net_loss_seconds

    @property
    def gross_seconds(self) -> float:
        return self.components.gross_seconds

    @property
    def uncertainty_radius_seconds(self) -> float:
        return self.circuit_profile.profile_for(self.request.condition).uncertainty_radius_seconds

    @property
    def net_time_gain(self) -> bool:
        return self.loss_seconds < 0.0

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "request": self.request.payload(),
            "circuit_profile_fingerprint": (self.circuit_profile.fingerprint()),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "components": self.components.payload(),
            "loss_seconds": self.loss_seconds,
            "lower_loss_seconds": self.lower_loss_seconds,
            "upper_loss_seconds": self.upper_loss_seconds,
            "uncertainty_radius_seconds": (self.uncertainty_radius_seconds),
            "net_time_gain": self.net_time_gain,
            "evidence": self.circuit_profile.evidence.value,
            "coverage_calibrated": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitLossModel:
    """Estimate pit-stop cost from explicit circuit profiles."""

    def __init__(
        self,
        circuit_profile: PitLossCircuitProfile,
        configuration: PitLossConfig | None = None,
    ) -> None:
        if not isinstance(
            circuit_profile,
            PitLossCircuitProfile,
        ):
            raise PitLossError("Invalid circuit profile.")

        self.circuit_profile = circuit_profile
        self.configuration = configuration if configuration is not None else PitLossConfig()

        if not isinstance(self.configuration, PitLossConfig):
            raise PitLossError("Invalid pit-loss configuration.")

    def predict(
        self,
        request: PitLossRequest,
    ) -> PitLossEstimate:
        if not isinstance(request, PitLossRequest):
            raise PitLossError("Invalid pit-loss request.")

        if request.circuit_id != self.circuit_profile.circuit_id:
            raise PitLossError("Circuit profile mismatch.")

        profile = self.circuit_profile.profile_for(request.condition)

        components = replace(
            profile.components,
            delay_seconds=(profile.components.delay_seconds + request.additional_delay_seconds),
        )

        loss = components.net_loss_seconds
        radius = profile.uncertainty_radius_seconds

        return PitLossEstimate(
            request=request,
            circuit_profile=self.circuit_profile,
            configuration=self.configuration,
            components=components,
            lower_loss_seconds=loss - radius,
            upper_loss_seconds=loss + radius,
        )

    def predict_many(
        self,
        requests: tuple[PitLossRequest, ...],
    ) -> tuple[PitLossEstimate, ...]:
        if not isinstance(requests, tuple):
            raise PitLossError("Pit-loss requests must be a tuple.")

        return tuple(self.predict(request) for request in requests)
