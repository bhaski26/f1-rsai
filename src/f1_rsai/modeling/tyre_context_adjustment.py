from __future__ import annotations

from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
    AdjustedTyreObservation,
    TyreContextComponents,
    TyreContextConfig,
    TyreContextEvidence,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    validate_finite_number,
    validate_integer,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TyreFeatureDataset,
    TyrePaceObservation,
)


def calculate_fuel_change(
    elapsed_race_laps: int,
    config: TyreContextConfig,
) -> float:
    validate_integer(
        "elapsed_race_laps",
        elapsed_race_laps,
        minimum=0,
    )

    value = -elapsed_race_laps * config.fuel_effect_seconds_per_lap

    validate_finite_number(
        "fuel_change_seconds",
        value,
    )

    return 0.0 if value == 0.0 else value


def calculate_track_change(
    elapsed_race_laps: int,
    config: TyreContextConfig,
) -> float:
    validate_integer(
        "elapsed_race_laps",
        elapsed_race_laps,
        minimum=0,
    )

    if not config.enable_track_adjustment:
        return 0.0

    value = elapsed_race_laps * config.track_evolution_seconds_per_lap

    validate_finite_number(
        "track_change_seconds",
        value,
    )

    return 0.0 if value == 0.0 else value


class TyreContextAdjuster:
    def __init__(
        self,
        config: TyreContextConfig | None = None,
    ) -> None:
        self.config = config or TyreContextConfig()

    def components(
        self,
        elapsed_race_laps: int,
    ) -> TyreContextComponents:
        fuel = calculate_fuel_change(
            elapsed_race_laps,
            self.config,
        )

        track = calculate_track_change(
            elapsed_race_laps,
            self.config,
        )

        result = TyreContextComponents(
            fuel_change_seconds=fuel,
            track_change_seconds=track,
            fuel_evidence=(
                TyreContextEvidence.ASSUMED
                if self.config.enable_fuel_adjustment
                else TyreContextEvidence.UNAVAILABLE
            ),
            track_evidence=(
                TyreContextEvidence.ASSUMED
                if self.config.enable_track_adjustment
                else TyreContextEvidence.UNAVAILABLE
            ),
        )

        limit = self.config.maximum_absolute_adjustment_seconds

        if any(
            abs(value) > limit
            for value in (
                result.fuel_change_seconds,
                result.track_change_seconds,
                result.total_context_change_seconds,
            )
        ):
            raise TyreDegradationError("Context adjustment exceeds configured limit.")

        return result

    def adjust_observation(
        self,
        observation: TyrePaceObservation,
    ) -> AdjustedTyreObservation:
        elapsed = observation.race_lap - observation.reference_race_lap

        context = self.components(elapsed)

        return AdjustedTyreObservation(
            observation=observation,
            context=context,
            configuration_fingerprint=(self.config.fingerprint),
        )

    def adjust(
        self,
        dataset: TyreFeatureDataset,
    ) -> AdjustedTyreDataset:
        adjusted = tuple(
            sorted(
                (self.adjust_observation(observation) for observation in dataset.observations),
                key=lambda row: row.row_key,
            )
        )

        if len(adjusted) != dataset.observation_count:
            raise TyreDegradationError("Adjustment changed observation inventory.")

        return AdjustedTyreDataset(
            source_dataset_fingerprint=(dataset.source_dataset_fingerprint),
            feature_dataset_fingerprint=dataset.fingerprint,
            extraction_fingerprint=(dataset.extraction_fingerprint),
            configuration_fingerprint=(self.config.fingerprint),
            observations=adjusted,
        )


def restore_observed_pace_change(
    adjusted_pace_change_seconds: float,
    context: TyreContextComponents,
) -> float:
    validate_finite_number(
        "adjusted_pace_change_seconds",
        adjusted_pace_change_seconds,
    )

    observed = adjusted_pace_change_seconds + context.total_context_change_seconds

    validate_finite_number(
        "observed_pace_change_seconds",
        observed,
    )

    return observed
