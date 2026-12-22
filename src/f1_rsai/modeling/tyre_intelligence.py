"""Unified frozen-model tyre intelligence."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_calibrated_inference import (
    TyreCalibratedInferenceEngine,
)
from f1_rsai.modeling.tyre_cliff_contract import TyreCliffConfig
from f1_rsai.modeling.tyre_cliff_detection import (
    TyreCliffDetectionResult,
    TyreCliffDetector,
)
from f1_rsai.modeling.tyre_composite_life import (
    TyreLifeScenario,
    evaluate_composite_life,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import TyreHierarchyDomainError
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
    TyreHierarchyInferenceResult,
)
from f1_rsai.modeling.tyre_intelligence_contract import (
    TYRE_INTELLIGENCE_VERSION,
    TyreCompetitiveLife,
    TyreIntelligenceForecastPoint,
    TyreIntelligenceLimit,
    TyreIntelligenceRequest,
)
from f1_rsai.modeling.tyre_life_contract import TyreLifeConfig


@dataclass(frozen=True, slots=True)
class TyreIntelligenceResult:
    request: TyreIntelligenceRequest
    configuration: TyreLifeConfig
    current_prediction: TyreHierarchyInferenceResult
    calibration_artifact_fingerprint: str | None
    forecast: tuple[TyreIntelligenceForecastPoint, ...]
    terminal_reasons: tuple[TyreIntelligenceLimit, ...]
    nominal_life: TyreCompetitiveLife
    conservative_life: TyreCompetitiveLife | None
    optimistic_life: TyreCompetitiveLife | None
    cliff: TyreCliffDetectionResult

    def __post_init__(self) -> None:
        if not self.forecast:
            raise TyreDegradationError("Intelligence result requires a forecast.")

        if self.calibration_artifact_fingerprint is not None:
            validate_digest(
                "calibration_artifact_fingerprint",
                self.calibration_artifact_fingerprint,
            )

        prediction_request = self.current_prediction.request

        if (
            prediction_request.compound != self.request.compound
            or prediction_request.driver_id != self.request.driver_id
            or prediction_request.circuit_id != self.request.circuit_id
            or prediction_request.tyre_age_laps != self.request.current_age_laps
            or prediction_request.reference_age_laps != self.request.reference_age_laps
        ):
            raise TyreDegradationError("Current prediction request mismatch.")

        initial = self.forecast[0]

        if initial.tyre_age_laps != self.request.current_age_laps:
            raise TyreDegradationError("Forecast current age mismatch.")

        if initial.total_degradation_seconds != self.current_prediction.degradation_seconds:
            raise TyreDegradationError("Forecast current degradation mismatch.")

        if (
            initial.marginal_rate_seconds_per_lap
            != self.current_prediction.prediction.marginal_rate_seconds_per_lap
        ):
            raise TyreDegradationError("Forecast current marginal rate mismatch.")

        final = self.forecast[-1]

        if final.additional_laps > self.request.remaining_race_laps:
            raise TyreDegradationError("Forecast exceeds remaining race distance.")

        if final.additional_laps > self.configuration.maximum_forecast_laps:
            raise TyreDegradationError("Forecast exceeds configured horizon.")

        if final.tyre_age_laps > self.configuration.maximum_tyre_age_laps:
            raise TyreDegradationError("Forecast exceeds configured tyre age.")

        if self.calibration_artifact_fingerprint is None and any(
            point.radius_seconds is not None for point in self.forecast
        ):
            raise TyreDegradationError("Unbound calibration radius.")

        for scenario, supplied in (
            (
                TyreLifeScenario.NOMINAL,
                self.nominal_life,
            ),
            (
                TyreLifeScenario.CONSERVATIVE,
                self.conservative_life,
            ),
            (
                TyreLifeScenario.OPTIMISTIC,
                self.optimistic_life,
            ),
        ):
            expected = evaluate_composite_life(
                self.forecast,
                self.configuration,
                self.terminal_reasons,
                scenario=scenario,
            )

            if expected != supplied:
                raise TyreDegradationError("Competitive-life result mismatch.")

        expected_cliff = TyreCliffDetector(self.cliff.configuration).detect(self.request.history)

        if expected_cliff != self.cliff:
            raise TyreDegradationError("Cliff history assessment mismatch.")

    @property
    def uncertainty_available(self) -> bool:
        return self.conservative_life is not None and self.optimistic_life is not None

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": TYRE_INTELLIGENCE_VERSION,
            "request": self.request.payload(),
            "configuration": self.configuration.payload(),
            "current_prediction": (self.current_prediction.payload()),
            "calibration_artifact_fingerprint": (self.calibration_artifact_fingerprint),
            "forecast": [point.payload() for point in self.forecast],
            "terminal_reasons": [reason.value for reason in self.terminal_reasons],
            "nominal_life": self.nominal_life.payload(),
            "conservative_life": (
                self.conservative_life.payload() if self.conservative_life is not None else None
            ),
            "optimistic_life": (
                self.optimistic_life.payload() if self.optimistic_life is not None else None
            ),
            "cliff": self.cliff.payload(),
            "uncertainty_available": self.uncertainty_available,
            "marginal_rate_uncertainty_estimated": False,
            "remaining_life_coverage_calibrated": False,
            "physical_tyre_life_established": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreIntelligenceEngine:
    """Combine hierarchical inference, life sensitivity and cliff evidence."""

    def __init__(
        self,
        inference: TyreHierarchyInferenceEngine,
        *,
        calibration: TyreCalibratedInferenceEngine | None = None,
        configuration: TyreLifeConfig | None = None,
        cliff_configuration: TyreCliffConfig | None = None,
    ) -> None:
        if calibration is not None and (
            calibration.inference.artifact.fingerprint() != inference.artifact.fingerprint()
        ):
            raise TyreDegradationError("Calibration belongs to another inference artifact.")

        self.inference = inference
        self.calibration = calibration

        self.configuration = configuration if configuration is not None else TyreLifeConfig()

        if self.configuration.allow_extrapolation:
            raise TyreDegradationError("Unified intelligence does not permit extrapolation.")

        self.cliff_detector = TyreCliffDetector(cliff_configuration)

    def _predict(
        self,
        request: TyreIntelligenceRequest,
        age: int,
    ) -> tuple[TyreHierarchyInferenceResult, float | None]:
        inference_request = TyreHierarchyInferenceRequest(
            compound=request.compound,
            driver_id=request.driver_id,
            circuit_id=request.circuit_id,
            tyre_age_laps=float(age),
            reference_age_laps=float(request.reference_age_laps),
        )

        if self.calibration is None:
            return (
                self.inference.predict(inference_request),
                None,
            )

        calibrated = self.calibration.predict(inference_request)

        return (
            calibrated.inference,
            calibrated.interval.radius_seconds,
        )

    def assess(
        self,
        request: TyreIntelligenceRequest,
    ) -> TyreIntelligenceResult:
        configuration = self.configuration

        if request.current_age_laps > configuration.maximum_tyre_age_laps:
            raise TyreDegradationError("Current age exceeds competitive-life age limit.")

        current, current_radius = self._predict(
            request,
            request.current_age_laps,
        )

        current_degradation = current.degradation_seconds

        forecast: list[TyreIntelligenceForecastPoint] = [
            TyreIntelligenceForecastPoint(
                additional_laps=0,
                tyre_age_laps=request.current_age_laps,
                total_degradation_seconds=current_degradation,
                additional_degradation_seconds=0.0,
                marginal_rate_seconds_per_lap=(current.prediction.marginal_rate_seconds_per_lap),
                radius_seconds=current_radius,
            )
        ]

        horizon = min(
            configuration.maximum_forecast_laps,
            request.remaining_race_laps,
            configuration.maximum_tyre_age_laps - request.current_age_laps,
        )

        terminal: list[TyreIntelligenceLimit] = []

        for offset in range(1, horizon + 1):
            age = request.current_age_laps + offset

            try:
                prediction, radius = self._predict(
                    request,
                    age,
                )

            except TyreHierarchyDomainError:
                terminal.append(TyreIntelligenceLimit.MODEL_DOMAIN)
                break

            additional = prediction.degradation_seconds - current_degradation

            if additional < -1e-9:
                raise TyreDegradationError("Composite degradation decreased with tyre age.")

            forecast.append(
                TyreIntelligenceForecastPoint(
                    additional_laps=offset,
                    tyre_age_laps=age,
                    total_degradation_seconds=(prediction.degradation_seconds),
                    additional_degradation_seconds=max(
                        0.0,
                        additional,
                    ),
                    marginal_rate_seconds_per_lap=(
                        prediction.prediction.marginal_rate_seconds_per_lap
                    ),
                    radius_seconds=radius,
                )
            )

        evaluated = forecast[-1].additional_laps

        if evaluated == configuration.maximum_forecast_laps:
            terminal.append(TyreIntelligenceLimit.FORECAST_HORIZON)

        if evaluated == request.remaining_race_laps:
            terminal.append(TyreIntelligenceLimit.RACE_DISTANCE)

        if forecast[-1].tyre_age_laps == configuration.maximum_tyre_age_laps:
            terminal.append(TyreIntelligenceLimit.MAXIMUM_TYRE_AGE)

        frozen_forecast = tuple(forecast)
        terminal_reasons = tuple(terminal)

        nominal = evaluate_composite_life(
            frozen_forecast,
            configuration,
            terminal_reasons,
        )

        if nominal is None:
            raise TyreDegradationError("Nominal competitive life unexpectedly unavailable.")

        conservative = evaluate_composite_life(
            frozen_forecast,
            configuration,
            terminal_reasons,
            scenario=TyreLifeScenario.CONSERVATIVE,
        )

        optimistic = evaluate_composite_life(
            frozen_forecast,
            configuration,
            terminal_reasons,
            scenario=TyreLifeScenario.OPTIMISTIC,
        )

        calibration_digest = (
            self.calibration.calibration.fingerprint() if self.calibration is not None else None
        )

        return TyreIntelligenceResult(
            request=request,
            configuration=configuration,
            current_prediction=current,
            calibration_artifact_fingerprint=calibration_digest,
            forecast=frozen_forecast,
            terminal_reasons=terminal_reasons,
            nominal_life=nominal,
            conservative_life=conservative,
            optimistic_life=optimistic,
            cliff=self.cliff_detector.detect(request.history),
        )

    def assess_many(
        self,
        requests: tuple[TyreIntelligenceRequest, ...],
    ) -> tuple[TyreIntelligenceResult, ...]:
        return tuple(self.assess(request) for request in requests)
