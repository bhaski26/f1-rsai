"""Assess opponent-relative catching and projected timing-order changes."""

from dataclasses import dataclass
from enum import Enum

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


class PitOpponentTrend(str, Enum):
    """Projected timing relationships, not confirmed physical overtakes."""

    CLOSING = "closing"
    SEPARATING = "separating"
    STABLE = "stable"
    PROJECTED_PASS = "projected_pass"
    PROJECTED_LOSS = "projected_loss"
    PIT_AFFECTED = "pit_affected"
    TIMING_TIE = "timing_tie"


@dataclass(frozen=True, slots=True)
class PitOvertakingConfig:
    opportunity_gap_seconds: float = 1.0
    minimum_closing_rate_seconds: float = 0.1
    stable_tolerance_seconds: float = 0.01

    def __post_init__(self) -> None:
        for name, value in (
            (
                "opportunity_gap_seconds",
                self.opportunity_gap_seconds,
            ),
            (
                "minimum_closing_rate_seconds",
                self.minimum_closing_rate_seconds,
            ),
            (
                "stable_tolerance_seconds",
                self.stable_tolerance_seconds,
            ),
        ):
            validate_finite_number(
                name,
                value,
                minimum=0.0,
            )

        if self.opportunity_gap_seconds <= 0:
            raise PitTrafficError("Opportunity gap must be positive.")

        if self.minimum_closing_rate_seconds <= self.stable_tolerance_seconds:
            raise PitTrafficError("Closing-rate threshold must exceed stability tolerance.")

    def payload(self) -> dict[str, object]:
        return {
            "opportunity_gap_seconds": (self.opportunity_gap_seconds),
            "minimum_closing_rate_seconds": (self.minimum_closing_rate_seconds),
            "stable_tolerance_seconds": (self.stable_tolerance_seconds),
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitOpponentAssessment:
    """One lap of relative timing evolution for one opponent."""

    driver_id: str
    race_lap: int
    start_gap_seconds: float
    end_gap_seconds: float
    subject_pitted: bool
    configuration: PitOvertakingConfig
    opponent_pitted: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.driver_id, str)
            or not self.driver_id
            or self.driver_id.strip() != self.driver_id
        ):
            raise PitTrafficError("Invalid opponent identifier.")

        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=2,
        )

        validate_finite_number(
            "start_gap_seconds",
            self.start_gap_seconds,
        )

        validate_finite_number(
            "end_gap_seconds",
            self.end_gap_seconds,
        )

        if not isinstance(self.subject_pitted, bool):
            raise PitTrafficError("Invalid pit-stop indicator.")

        if not isinstance(self.opponent_pitted, bool):
            raise PitTrafficError("Invalid opponent pit-stop indicator.")

    @property
    def pit_affected(self) -> bool:
        return self.subject_pitted or self.opponent_pitted

    @property
    def closing_rate_seconds(self) -> float:
        return self.start_gap_seconds - self.end_gap_seconds

    @property
    def trend(self) -> PitOpponentTrend:
        if self.pit_affected:
            return PitOpponentTrend.PIT_AFFECTED

        if self.start_gap_seconds == 0 or self.end_gap_seconds == 0:
            return PitOpponentTrend.TIMING_TIE

        if self.start_gap_seconds > 0 and self.end_gap_seconds < 0:
            return PitOpponentTrend.PROJECTED_PASS

        if self.start_gap_seconds < 0 and self.end_gap_seconds > 0:
            return PitOpponentTrend.PROJECTED_LOSS

        if abs(self.closing_rate_seconds) <= self.configuration.stable_tolerance_seconds:
            return PitOpponentTrend.STABLE

        if abs(self.end_gap_seconds) < abs(self.start_gap_seconds):
            return PitOpponentTrend.CLOSING

        return PitOpponentTrend.SEPARATING

    @property
    def passing_opportunity(self) -> bool:
        return (
            not self.pit_affected
            and self.start_gap_seconds > 0
            and 0 < self.end_gap_seconds <= self.configuration.opportunity_gap_seconds
            and self.closing_rate_seconds >= self.configuration.minimum_closing_rate_seconds
        )

    @property
    def projected_laps_to_catch(self) -> float | None:
        if self.pit_affected:
            return None

        if self.end_gap_seconds <= 0:
            return None

        if self.start_gap_seconds <= 0:
            return None

        if self.closing_rate_seconds < self.configuration.minimum_closing_rate_seconds:
            return None

        return self.end_gap_seconds / self.closing_rate_seconds

    def payload(self) -> dict[str, object]:
        return {
            "driver_id": self.driver_id,
            "race_lap": self.race_lap,
            "start_gap_seconds": self.start_gap_seconds,
            "end_gap_seconds": self.end_gap_seconds,
            "closing_rate_seconds": self.closing_rate_seconds,
            "subject_pitted": self.subject_pitted,
            "opponent_pitted": self.opponent_pitted,
            "pit_affected": self.pit_affected,
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "trend": self.trend.value,
            "passing_opportunity": self.passing_opportunity,
            "projected_laps_to_catch": (self.projected_laps_to_catch),
            "physical_overtake_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def build_assessments(
    forecast: PitTrafficForecast,
    configuration: PitOvertakingConfig,
) -> tuple[PitOpponentAssessment, ...]:
    assessments: list[PitOpponentAssessment] = []

    opponents = sorted(
        forecast.context.opponents,
        key=lambda item: item.driver_id,
    )

    for lap in forecast.laps:
        for opponent in opponents:
            start_gap = lap.start_time_seconds - opponent.passage_at(lap.race_lap - 1)

            end_gap = lap.end_time_seconds - opponent.passage_at(lap.race_lap)

            assessments.append(
                PitOpponentAssessment(
                    driver_id=opponent.driver_id,
                    race_lap=lap.race_lap,
                    start_gap_seconds=start_gap,
                    end_gap_seconds=end_gap,
                    subject_pitted=lap.rejoin_gap is not None,
                    opponent_pitted=opponent.pits_on(lap.race_lap),
                    configuration=configuration,
                )
            )

    return tuple(assessments)


@dataclass(frozen=True, slots=True)
class PitOvertakingResult:
    forecast: PitTrafficForecast
    configuration: PitOvertakingConfig
    assessments: tuple[PitOpponentAssessment, ...]

    def __post_init__(self) -> None:
        expected = build_assessments(
            self.forecast,
            self.configuration,
        )

        if self.assessments != expected:
            raise PitTrafficError("Opponent assessments do not match the traffic forecast.")

    @property
    def opportunities(self) -> tuple[PitOpponentAssessment, ...]:
        return tuple(
            assessment for assessment in self.assessments if assessment.passing_opportunity
        )

    @property
    def projected_passes(self) -> tuple[PitOpponentAssessment, ...]:
        return tuple(
            assessment
            for assessment in self.assessments
            if assessment.trend == PitOpponentTrend.PROJECTED_PASS
        )

    @property
    def projected_losses(self) -> tuple[PitOpponentAssessment, ...]:
        return tuple(
            assessment
            for assessment in self.assessments
            if assessment.trend == PitOpponentTrend.PROJECTED_LOSS
        )

    @property
    def pit_affected_assessments(
        self,
    ) -> tuple[PitOpponentAssessment, ...]:
        return tuple(assessment for assessment in self.assessments if assessment.pit_affected)

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "forecast_fingerprint": self.forecast.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "assessments": [assessment.payload() for assessment in self.assessments],
            "opportunity_count": len(self.opportunities),
            "projected_pass_count": len(self.projected_passes),
            "projected_loss_count": len(self.projected_losses),
            "pit_affected_count": len(self.pit_affected_assessments),
            "physical_overtakes_verified": False,
            "overtaking_probability_calibrated": False,
            "declared_opponent_pit_events_used": True,
            "opponent_pit_events_identified": False,
            "opponent_pit_event_completeness_verified": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitOvertakingAnalyzer:
    """Identify timing-based opportunities without claiming overtakes."""

    def __init__(
        self,
        configuration: PitOvertakingConfig | None = None,
    ) -> None:
        self.configuration = configuration if configuration is not None else PitOvertakingConfig()

    def evaluate(
        self,
        forecast: PitTrafficForecast,
    ) -> PitOvertakingResult:
        return PitOvertakingResult(
            forecast=forecast,
            configuration=self.configuration,
            assessments=build_assessments(
                forecast,
                self.configuration,
            ),
        )
