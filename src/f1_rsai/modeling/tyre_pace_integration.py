"""Compose baseline pace and counterfactual tyre degradation."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_inference import (
    TyreInferenceEngine,
)
from f1_rsai.modeling.tyre_pace_contract import (
    TyrePaceError,
    TyrePaceRequest,
    TyrePaceResult,
)


@dataclass(frozen=True, slots=True)
class TyrePaceConfig:
    minimum_lap_time_seconds: float = 30.0
    maximum_lap_time_seconds: float = 300.0

    maximum_absolute_tyre_change_seconds: float = 30.0
    maximum_absolute_context_change_seconds: float = 15.0

    def __post_init__(self) -> None:
        validate_finite_number(
            "minimum_lap_time_seconds",
            self.minimum_lap_time_seconds,
            minimum=1.0,
        )

        validate_finite_number(
            "maximum_lap_time_seconds",
            self.maximum_lap_time_seconds,
            minimum=self.minimum_lap_time_seconds,
        )

        validate_finite_number(
            "maximum_absolute_tyre_change_seconds",
            self.maximum_absolute_tyre_change_seconds,
            minimum=0.0,
        )

        validate_finite_number(
            "maximum_absolute_context_change_seconds",
            self.maximum_absolute_context_change_seconds,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "minimum_lap_time_seconds": (self.minimum_lap_time_seconds),
            "maximum_lap_time_seconds": (self.maximum_lap_time_seconds),
            "maximum_absolute_tyre_change_seconds": (self.maximum_absolute_tyre_change_seconds),
            "maximum_absolute_context_change_seconds": (
                self.maximum_absolute_context_change_seconds
            ),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyrePaceIntegrator:
    """Research-only tyre-aware pace composition."""

    def __init__(
        self,
        inference: TyreInferenceEngine,
        config: TyrePaceConfig | None = None,
    ) -> None:
        self.inference = inference
        self.configuration = config if config is not None else TyrePaceConfig()

    def predict(
        self,
        request: TyrePaceRequest,
    ) -> TyrePaceResult:
        config = self.configuration

        validate_finite_number(
            "baseline_lap_time_seconds",
            request.baseline_lap_time_seconds,
            minimum=config.minimum_lap_time_seconds,
            maximum=config.maximum_lap_time_seconds,
        )

        scenario = self.inference.predict(request.scenario)

        baseline = (
            self.inference.predict(request.baseline_tyre)
            if request.baseline_tyre is not None
            else None
        )

        baseline_degradation = baseline.degradation_seconds if baseline is not None else 0.0

        tyre_change = scenario.degradation_seconds - baseline_degradation

        context_change = request.context_change_seconds

        if abs(tyre_change) > config.maximum_absolute_tyre_change_seconds:
            raise TyrePaceError("Tyre adjustment exceeds configured limit.")

        for component in (
            request.fuel_change_seconds,
            request.track_change_seconds,
            context_change,
        ):
            if abs(component) > config.maximum_absolute_context_change_seconds:
                raise TyrePaceError("Context adjustment exceeds configured limit.")

        predicted_pace = request.baseline_lap_time_seconds + tyre_change + context_change

        validate_finite_number(
            "predicted_lap_time_seconds",
            predicted_pace,
            minimum=config.minimum_lap_time_seconds,
            maximum=config.maximum_lap_time_seconds,
        )

        return TyrePaceResult(
            request=request,
            scenario_prediction=scenario,
            baseline_prediction=baseline,
            tyre_change_seconds=tyre_change,
            context_change_seconds=context_change,
            predicted_lap_time_seconds=predicted_pace,
        )

    def predict_many(
        self,
        requests: tuple[TyrePaceRequest, ...],
    ) -> tuple[TyrePaceResult, ...]:
        return tuple(self.predict(request) for request in requests)
