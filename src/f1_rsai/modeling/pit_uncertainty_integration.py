"""Integrate strategy forecasts with probability-weighted risk evaluation."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_uncertainty_contract import (
    PitRiskConfig,
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitScenarioForecast,
    PitScenarioForecaster,
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_model import (
    PitScenarioTime,
    PitStrategyRiskModel,
    PitStrategyRiskResult,
    PitStrategyTimeDistribution,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import PitScenarioSet
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


@dataclass(frozen=True, slots=True)
class PitUncertaintyResult:
    """Complete scenario forecasts and their derived risk statistics."""

    baseline: PitUncertaintyBaseline
    scenario_set: PitScenarioSet
    configuration: PitRiskConfig
    forecasts: tuple[PitScenarioForecast, ...]

    def __post_init__(self) -> None:
        if not isinstance(
            self.baseline,
            PitUncertaintyBaseline,
        ):
            raise PitUncertaintyError("Invalid uncertainty baseline.")

        if not isinstance(
            self.scenario_set,
            PitScenarioSet,
        ):
            raise PitUncertaintyError("Invalid uncertainty scenario set.")

        if not isinstance(
            self.configuration,
            PitRiskConfig,
        ):
            raise PitUncertaintyError("Invalid uncertainty risk configuration.")

        if not isinstance(self.forecasts, tuple):
            raise PitUncertaintyError("Scenario forecasts must be a tuple.")

        seen: set[str] = set()

        for forecast in self.forecasts:
            if not isinstance(
                forecast,
                PitScenarioForecast,
            ):
                raise PitUncertaintyError("Invalid scenario forecast.")

            if forecast.baseline != self.baseline:
                raise PitUncertaintyError("Scenario forecast baseline mismatch.")

            scenario_id = forecast.scenario.scenario_id

            if scenario_id in seen:
                raise PitUncertaintyError("Duplicate scenario forecast.")

            seen.add(scenario_id)

            if forecast.scenario != self.scenario_set.scenario_for(scenario_id):
                raise PitUncertaintyError("Scenario forecast inputs mismatch.")

        if seen != set(self.scenario_set.distribution.scenario_ids):
            raise PitUncertaintyError("Scenario forecasts must cover every scenario.")

        # Force validation of all derived risk statistics.
        _ = self.risk

    @property
    def ordered_forecasts(
        self,
    ) -> tuple[PitScenarioForecast, ...]:
        return tuple(
            sorted(
                self.forecasts,
                key=lambda item: item.scenario.scenario_id,
            )
        )

    @property
    def time_distribution(
        self,
    ) -> PitStrategyTimeDistribution:
        return PitStrategyTimeDistribution(
            strategy_fingerprint=(self.baseline.strategy_fingerprint),
            distribution=self.scenario_set.distribution,
            outcomes=tuple(
                PitScenarioTime(
                    scenario_id=forecast.scenario.scenario_id,
                    remaining_time_seconds=(forecast.remaining_time_seconds),
                    forecast_fingerprint=forecast.fingerprint(),
                )
                for forecast in self.ordered_forecasts
            ),
        )

    @property
    def risk(self) -> PitStrategyRiskResult:
        return PitStrategyRiskModel(self.configuration).evaluate(self.time_distribution)

    @property
    def expected_adjustment_seconds(self) -> float:
        return self.risk.expected_time_seconds - self.baseline.nominal_time_seconds

    @property
    def worst_adjustment_seconds(self) -> float:
        return self.time_distribution.worst_case_seconds - self.baseline.nominal_time_seconds

    @property
    def best_adjustment_seconds(self) -> float:
        return self.time_distribution.best_case_seconds - self.baseline.nominal_time_seconds

    @property
    def deployment_authorized(self) -> bool:
        return False

    def forecast_for(
        self,
        scenario_id: str,
    ) -> PitScenarioForecast:
        for forecast in self.forecasts:
            if forecast.scenario.scenario_id == scenario_id:
                return forecast

        raise PitUncertaintyError(f"Unknown scenario forecast: {scenario_id}")

    def payload(self) -> dict[str, object]:
        return {
            "baseline_fingerprint": self.baseline.fingerprint(),
            "scenario_set_fingerprint": self.scenario_set.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "forecasts": [forecast.payload() for forecast in self.ordered_forecasts],
            "risk": self.risk.payload(),
            "expected_adjustment_seconds": (self.expected_adjustment_seconds),
            "worst_adjustment_seconds": (self.worst_adjustment_seconds),
            "best_adjustment_seconds": (self.best_adjustment_seconds),
            "all_scenarios_evaluated": True,
            "probabilities_calibrated": False,
            "predictive_coverage_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitUncertaintyEvaluator:
    """Evaluate all scenarios for one deterministic strategy forecast."""

    def __init__(
        self,
        configuration: PitRiskConfig | None = None,
    ) -> None:
        self.configuration = configuration if configuration is not None else PitRiskConfig()

        self.forecaster = PitScenarioForecaster()

    def evaluate(
        self,
        baseline: PitUncertaintyBaseline,
        scenario_set: PitScenarioSet,
    ) -> PitUncertaintyResult:
        return PitUncertaintyResult(
            baseline=baseline,
            scenario_set=scenario_set,
            configuration=self.configuration,
            forecasts=tuple(
                self.forecaster.evaluate(
                    baseline,
                    scenario,
                )
                for scenario in scenario_set.ordered_scenarios
            ),
        )
