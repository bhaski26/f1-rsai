"""Deterministic opponent-relative traffic estimation."""

from dataclasses import dataclass
from math import isclose

from f1_rsai.modeling.pit_traffic_contract import (
    PitTrafficConfig,
    PitTrafficContext,
    PitTrafficError,
    PitTrafficExposure,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitTrafficGap:
    """Timing-boundary gaps, not physical track distances."""

    context: PitTrafficContext
    race_lap: int
    passage_time_seconds: float

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=1,
        )

        validate_finite_number(
            "passage_time_seconds",
            self.passage_time_seconds,
            minimum=0.0,
        )

        if self.race_lap < self.context.completed_laps:
            raise PitTrafficError("Cannot forecast traffic before the timing origin.")

        if self.passage_time_seconds < self.context.elapsed_time_seconds:
            raise PitTrafficError("Passage time precedes the timing origin.")

        for opponent in self.context.opponents:
            opponent.passage_at(self.race_lap)

    @property
    def opponents_ahead(self) -> tuple[tuple[str, float], ...]:
        gaps = [
            (
                opponent.driver_id,
                self.passage_time_seconds - opponent.passage_at(self.race_lap),
            )
            for opponent in self.context.opponents
            if opponent.passage_at(self.race_lap) <= self.passage_time_seconds
        ]

        return tuple(sorted(gaps, key=lambda item: (item[1], item[0])))

    @property
    def opponents_behind(self) -> tuple[tuple[str, float], ...]:
        gaps = [
            (
                opponent.driver_id,
                opponent.passage_at(self.race_lap) - self.passage_time_seconds,
            )
            for opponent in self.context.opponents
            if opponent.passage_at(self.race_lap) > self.passage_time_seconds
        ]

        return tuple(sorted(gaps, key=lambda item: (item[1], item[0])))

    @property
    def nearest_ahead(self) -> tuple[str, float] | None:
        ahead = self.opponents_ahead
        return ahead[0] if ahead else None

    @property
    def nearest_behind(self) -> tuple[str, float] | None:
        behind = self.opponents_behind
        return behind[0] if behind else None

    @property
    def relative_rank(self) -> int:
        return len(self.opponents_ahead) + 1

    def payload(self) -> dict[str, object]:
        return {
            "context_fingerprint": self.context.fingerprint(),
            "race_lap": self.race_lap,
            "passage_time_seconds": self.passage_time_seconds,
            "opponents_ahead": self.opponents_ahead,
            "opponents_behind": self.opponents_behind,
            "nearest_ahead": self.nearest_ahead,
            "nearest_behind": self.nearest_behind,
            "relative_rank": self.relative_rank,
            "official_race_position_verified": False,
            "physical_pit_exit_verified": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def classify_exposure(
    gap: PitTrafficGap,
    configuration: PitTrafficConfig,
) -> PitTrafficExposure:
    ahead = gap.nearest_ahead

    if ahead is None:
        return PitTrafficExposure.CLEAN_AIR

    distance = ahead[1]

    if distance <= configuration.close_following_threshold_seconds:
        return PitTrafficExposure.CLOSE_FOLLOWING

    if distance < configuration.following_threshold_seconds:
        return PitTrafficExposure.FOLLOWING

    return PitTrafficExposure.CLEAN_AIR


def calculate_traffic_loss(
    gap: PitTrafficGap,
    configuration: PitTrafficConfig,
) -> float:
    """Continuous piecewise-linear assumed traffic loss."""

    ahead = gap.nearest_ahead

    if ahead is None:
        return 0.0

    distance = ahead[1]

    close = configuration.close_following_threshold_seconds
    following = configuration.following_threshold_seconds

    close_loss = configuration.maximum_close_following_loss_seconds
    following_loss = configuration.maximum_following_loss_seconds

    if distance >= following:
        return 0.0

    if distance >= close:
        fraction = (following - distance) / (following - close)

        return following_loss * fraction

    fraction = (close - distance) / close

    return following_loss + fraction * (close_loss - following_loss)


@dataclass(frozen=True, slots=True)
class PitTrafficEstimate:
    gap: PitTrafficGap
    configuration: PitTrafficConfig
    exposure: PitTrafficExposure
    loss_seconds: float

    def __post_init__(self) -> None:
        validate_finite_number(
            "loss_seconds",
            self.loss_seconds,
            minimum=0.0,
        )

        expected_exposure = classify_exposure(
            self.gap,
            self.configuration,
        )

        expected_loss = calculate_traffic_loss(
            self.gap,
            self.configuration,
        )

        if self.exposure != expected_exposure:
            raise PitTrafficError("Traffic exposure does not match the timing gap.")

        if not isclose(
            self.loss_seconds,
            expected_loss,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise PitTrafficError("Traffic loss does not match the configured model.")

    def payload(self) -> dict[str, object]:
        return {
            "gap_fingerprint": self.gap.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "exposure": self.exposure.value,
            "loss_seconds": self.loss_seconds,
            "historically_validated": False,
            "causal_effect_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitTrafficModel:
    """Estimate traffic exposure at a common timing boundary."""

    def __init__(
        self,
        configuration: PitTrafficConfig | None = None,
    ) -> None:
        self.configuration = configuration if configuration is not None else PitTrafficConfig()

    def predict(
        self,
        gap: PitTrafficGap,
    ) -> PitTrafficEstimate:
        if gap.race_lap - gap.context.completed_laps > self.configuration.maximum_forecast_laps:
            raise PitTrafficError("Traffic forecast exceeds its configured horizon.")

        return PitTrafficEstimate(
            gap=gap,
            configuration=self.configuration,
            exposure=classify_exposure(
                gap,
                self.configuration,
            ),
            loss_seconds=calculate_traffic_loss(
                gap,
                self.configuration,
            ),
        )
