"""Propagate joint uncertainty through deterministic strategy forecasts."""

from dataclasses import dataclass
from math import fsum, isclose

from f1_rsai.modeling.pit_race_time import PitRaceTimeResult
from f1_rsai.modeling.pit_traffic_integration import PitTrafficForecast
from f1_rsai.modeling.pit_uncertainty_contract import PitUncertaintyError
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitUncertainLap:
    """Deterministic lap components and pit-loss uncertainty bounds."""

    race_lap: int
    driving_time_seconds: float
    degradation_change_seconds: float
    compound_change_seconds: float
    fuel_change_seconds: float
    track_change_seconds: float
    pit_loss_seconds: float = 0.0
    lower_pit_loss_seconds: float = 0.0
    upper_pit_loss_seconds: float = 0.0
    traffic_loss_seconds: float = 0.0

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        for name, value in (
            ("driving_time_seconds", self.driving_time_seconds),
            (
                "degradation_change_seconds",
                self.degradation_change_seconds,
            ),
            (
                "compound_change_seconds",
                self.compound_change_seconds,
            ),
            ("fuel_change_seconds", self.fuel_change_seconds),
            ("track_change_seconds", self.track_change_seconds),
            ("pit_loss_seconds", self.pit_loss_seconds),
            (
                "lower_pit_loss_seconds",
                self.lower_pit_loss_seconds,
            ),
            (
                "upper_pit_loss_seconds",
                self.upper_pit_loss_seconds,
            ),
            ("traffic_loss_seconds", self.traffic_loss_seconds),
        ):
            validate_finite_number(name, value)

        if self.driving_time_seconds <= 0:
            raise PitUncertaintyError("Driving time must be positive.")

        if self.traffic_loss_seconds < 0:
            raise PitUncertaintyError("Traffic loss cannot be negative.")

        if not (
            self.lower_pit_loss_seconds <= self.pit_loss_seconds <= self.upper_pit_loss_seconds
        ):
            raise PitUncertaintyError("Invalid pit-loss uncertainty bounds.")

        if self.nominal_total_seconds <= 0:
            raise PitUncertaintyError("Nominal lap total must be positive.")

    @property
    def nominal_total_seconds(self) -> float:
        return fsum(
            (
                self.driving_time_seconds,
                self.pit_loss_seconds,
                self.traffic_loss_seconds,
            )
        )

    def payload(self) -> dict[str, object]:
        return {
            "race_lap": self.race_lap,
            "driving_time_seconds": self.driving_time_seconds,
            "degradation_change_seconds": (self.degradation_change_seconds),
            "compound_change_seconds": self.compound_change_seconds,
            "fuel_change_seconds": self.fuel_change_seconds,
            "track_change_seconds": self.track_change_seconds,
            "pit_loss_seconds": self.pit_loss_seconds,
            "lower_pit_loss_seconds": self.lower_pit_loss_seconds,
            "upper_pit_loss_seconds": self.upper_pit_loss_seconds,
            "traffic_loss_seconds": self.traffic_loss_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitUncertaintyBaseline:
    """Canonical forecast components used for scenario propagation."""

    strategy_fingerprint: str
    forecast_fingerprint: str
    laps: tuple[PitUncertainLap, ...]
    source_kind: str

    def __post_init__(self) -> None:
        validate_digest(
            "strategy_fingerprint",
            self.strategy_fingerprint,
        )

        validate_digest(
            "forecast_fingerprint",
            self.forecast_fingerprint,
        )

        if self.source_kind not in (
            "race_time",
            "traffic",
            "explicit_components",
        ):
            raise PitUncertaintyError("Unsupported uncertainty baseline source.")

        if not isinstance(self.laps, tuple):
            raise PitUncertaintyError("Baseline laps must be a tuple.")

        previous_lap: int | None = None

        for lap in self.laps:
            if not isinstance(lap, PitUncertainLap):
                raise PitUncertaintyError("Invalid baseline lap.")

            if previous_lap is not None and lap.race_lap != previous_lap + 1:
                raise PitUncertaintyError("Baseline laps must be consecutive.")

            previous_lap = lap.race_lap

        validate_finite_number(
            "nominal_time_seconds",
            self.nominal_time_seconds,
            minimum=0.0,
        )

    @property
    def nominal_time_seconds(self) -> float:
        return fsum(lap.nominal_total_seconds for lap in self.laps)

    def payload(self) -> dict[str, object]:
        return {
            "strategy_fingerprint": self.strategy_fingerprint,
            "forecast_fingerprint": self.forecast_fingerprint,
            "source_kind": self.source_kind,
            "laps": [lap.payload() for lap in self.laps],
            "nominal_time_seconds": self.nominal_time_seconds,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())

    @classmethod
    def from_race_time(
        cls,
        forecast: PitRaceTimeResult,
    ) -> "PitUncertaintyBaseline":
        if not isinstance(forecast, PitRaceTimeResult):
            raise PitUncertaintyError("Invalid race-time forecast.")

        losses = {loss.request.race_lap: loss for loss in forecast.pit_losses}

        laps: list[PitUncertainLap] = []

        for lap in forecast.laps:
            loss = losses.get(lap.race_lap)

            laps.append(
                PitUncertainLap(
                    race_lap=lap.race_lap,
                    driving_time_seconds=lap.lap_time_seconds,
                    degradation_change_seconds=(lap.degradation_change_seconds),
                    compound_change_seconds=(lap.compound_change_seconds),
                    fuel_change_seconds=lap.fuel_change_seconds,
                    track_change_seconds=lap.track_change_seconds,
                    pit_loss_seconds=(loss.loss_seconds if loss is not None else 0.0),
                    lower_pit_loss_seconds=(loss.lower_loss_seconds if loss is not None else 0.0),
                    upper_pit_loss_seconds=(loss.upper_loss_seconds if loss is not None else 0.0),
                )
            )

        result = cls(
            strategy_fingerprint=forecast.plan.fingerprint(),
            forecast_fingerprint=forecast.fingerprint(),
            laps=tuple(laps),
            source_kind="race_time",
        )

        if not isclose(
            result.nominal_time_seconds,
            forecast.remaining_race_time_seconds,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise PitUncertaintyError("Race-time baseline accounting mismatch.")

        return result

    @classmethod
    def from_traffic(
        cls,
        forecast: PitTrafficForecast,
    ) -> "PitUncertaintyBaseline":
        if not isinstance(forecast, PitTrafficForecast):
            raise PitUncertaintyError("Invalid traffic forecast.")

        baseline = cls.from_race_time(forecast.baseline)

        laps = tuple(
            PitUncertainLap(
                race_lap=lap.race_lap,
                driving_time_seconds=lap.driving_time_seconds,
                degradation_change_seconds=(lap.degradation_change_seconds),
                compound_change_seconds=(lap.compound_change_seconds),
                fuel_change_seconds=lap.fuel_change_seconds,
                track_change_seconds=lap.track_change_seconds,
                pit_loss_seconds=lap.pit_loss_seconds,
                lower_pit_loss_seconds=lap.lower_pit_loss_seconds,
                upper_pit_loss_seconds=lap.upper_pit_loss_seconds,
                traffic_loss_seconds=traffic.traffic_loss_seconds,
            )
            for lap, traffic in zip(
                baseline.laps,
                forecast.laps,
                strict=True,
            )
        )

        result = cls(
            strategy_fingerprint=baseline.strategy_fingerprint,
            forecast_fingerprint=forecast.fingerprint(),
            laps=laps,
            source_kind="traffic",
        )

        if not isclose(
            result.nominal_time_seconds,
            forecast.remaining_race_time_seconds,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise PitUncertaintyError("Traffic baseline accounting mismatch.")

        return result


def calculate_driving_time(
    lap: PitUncertainLap,
    factors: PitScenarioFactors,
) -> float:
    """Perturb signed pace components relative to the anchor."""

    return fsum(
        (
            lap.driving_time_seconds,
            lap.degradation_change_seconds * (factors.degradation_multiplier - 1.0),
            lap.compound_change_seconds * (factors.compound_offset_multiplier - 1.0),
            lap.fuel_change_seconds * (factors.fuel_multiplier - 1.0),
            lap.track_change_seconds * (factors.track_evolution_multiplier - 1.0),
            factors.additional_lap_seconds,
        )
    )


def calculate_pit_loss(
    lap: PitUncertainLap,
    factors: PitScenarioFactors,
) -> float:
    """Interpolate independently toward the lower or upper bound."""

    position = factors.pit_loss_position

    if position < 0:
        return fsum(
            (
                lap.pit_loss_seconds,
                (-position) * (lap.lower_pit_loss_seconds - lap.pit_loss_seconds),
            )
        )

    return fsum(
        (
            lap.pit_loss_seconds,
            position * (lap.upper_pit_loss_seconds - lap.pit_loss_seconds),
        )
    )


@dataclass(frozen=True, slots=True)
class PitScenarioLapResult:
    """Derived scenario-adjusted lap forecast."""

    baseline: PitUncertainLap
    factors: PitScenarioFactors

    def __post_init__(self) -> None:
        if not isinstance(
            self.baseline,
            PitUncertainLap,
        ):
            raise PitUncertaintyError("Invalid scenario lap baseline.")

        if not isinstance(
            self.factors,
            PitScenarioFactors,
        ):
            raise PitUncertaintyError("Invalid scenario lap factors.")

        for name, value in (
            (
                "driving_time_seconds",
                self.driving_time_seconds,
            ),
            ("pit_loss_seconds", self.pit_loss_seconds),
            ("traffic_loss_seconds", self.traffic_loss_seconds),
            ("total_time_seconds", self.total_time_seconds),
        ):
            validate_finite_number(name, value)

        if self.driving_time_seconds <= 0:
            raise PitUncertaintyError("Scenario driving time must be positive.")

        if self.total_time_seconds <= 0:
            raise PitUncertaintyError("Scenario total time must be positive.")

    @property
    def race_lap(self) -> int:
        return self.baseline.race_lap

    @property
    def driving_time_seconds(self) -> float:
        return calculate_driving_time(
            self.baseline,
            self.factors,
        )

    @property
    def pit_loss_seconds(self) -> float:
        return calculate_pit_loss(
            self.baseline,
            self.factors,
        )

    @property
    def traffic_loss_seconds(self) -> float:
        return self.baseline.traffic_loss_seconds * self.factors.traffic_multiplier

    @property
    def total_time_seconds(self) -> float:
        return fsum(
            (
                self.driving_time_seconds,
                self.pit_loss_seconds,
                self.traffic_loss_seconds,
            )
        )

    @property
    def adjustment_seconds(self) -> float:
        return self.total_time_seconds - self.baseline.nominal_total_seconds

    def payload(self) -> dict[str, object]:
        return {
            "baseline_fingerprint": self.baseline.fingerprint(),
            "factors_fingerprint": self.factors.fingerprint(),
            "race_lap": self.race_lap,
            "driving_time_seconds": self.driving_time_seconds,
            "pit_loss_seconds": self.pit_loss_seconds,
            "traffic_loss_seconds": self.traffic_loss_seconds,
            "total_time_seconds": self.total_time_seconds,
            "adjustment_seconds": self.adjustment_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitScenarioForecast:
    """Complete remaining race forecast under one joint scenario."""

    baseline: PitUncertaintyBaseline
    scenario: PitJointScenario
    laps: tuple[PitScenarioLapResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(
            self.baseline,
            PitUncertaintyBaseline,
        ):
            raise PitUncertaintyError("Invalid uncertainty baseline.")

        if not isinstance(
            self.scenario,
            PitJointScenario,
        ):
            raise PitUncertaintyError("Invalid forecast scenario.")

        if not isinstance(self.laps, tuple):
            raise PitUncertaintyError("Scenario laps must be a tuple.")

        expected = tuple(
            PitScenarioLapResult(
                baseline=lap,
                factors=self.scenario.factors,
            )
            for lap in self.baseline.laps
        )

        if self.laps != expected:
            raise PitUncertaintyError("Scenario lap results do not match their inputs.")

        validate_finite_number(
            "remaining_time_seconds",
            self.remaining_time_seconds,
            minimum=0.0,
        )

    @property
    def remaining_time_seconds(self) -> float:
        return fsum(lap.total_time_seconds for lap in self.laps)

    @property
    def driving_time_seconds(self) -> float:
        return fsum(lap.driving_time_seconds for lap in self.laps)

    @property
    def pit_loss_seconds(self) -> float:
        return fsum(lap.pit_loss_seconds for lap in self.laps)

    @property
    def traffic_loss_seconds(self) -> float:
        return fsum(lap.traffic_loss_seconds for lap in self.laps)

    @property
    def adjustment_seconds(self) -> float:
        return self.remaining_time_seconds - self.baseline.nominal_time_seconds

    def payload(self) -> dict[str, object]:
        return {
            "baseline_fingerprint": self.baseline.fingerprint(),
            "scenario_fingerprint": self.scenario.fingerprint(),
            "laps": [lap.payload() for lap in self.laps],
            "remaining_time_seconds": self.remaining_time_seconds,
            "driving_time_seconds": self.driving_time_seconds,
            "pit_loss_seconds": self.pit_loss_seconds,
            "traffic_loss_seconds": self.traffic_loss_seconds,
            "adjustment_seconds": self.adjustment_seconds,
            "traffic_dynamically_recomputed": False,
            "joint_uncertainty_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitScenarioForecaster:
    """Evaluate explicit component perturbations without double counting."""

    def evaluate(
        self,
        baseline: PitUncertaintyBaseline,
        scenario: PitJointScenario,
    ) -> PitScenarioForecast:
        return PitScenarioForecast(
            baseline=baseline,
            scenario=scenario,
            laps=tuple(
                PitScenarioLapResult(
                    baseline=lap,
                    factors=scenario.factors,
                )
                for lap in baseline.laps
            ),
        )
