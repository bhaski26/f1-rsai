from __future__ import annotations

from itertools import pairwise
from statistics import fmean, pstdev

from f1_rsai.data.canonical_race import SessionType
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TyreFeatureConfig,
    TyreFeatureDataset,
    TyreFeatureRow,
    TyreFeatures,
    TyrePaceObservation,
    TyreTrainingRow,
)
from f1_rsai.modeling.tyre_stint_contract import (
    TyreStintDataset,
    TyreStintExtractionConfig,
    TyreStintObservation,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    lap_exclusion_reason,
)


class TyreFeatureBuilder:
    def __init__(
        self,
        config: TyreFeatureConfig | None = None,
        *,
        eligibility: TyreStintExtractionConfig | None = None,
    ) -> None:
        self.config = config or TyreFeatureConfig()
        self.eligibility = eligibility or TyreStintExtractionConfig()

    def _validate_history(
        self,
        history: tuple[TyreStintObservation, ...],
    ) -> None:
        if not history:
            raise TyreDegradationError("Feature history cannot be empty.")

        reference = history[0]

        for observation in history:
            if observation.identity != reference.identity:
                raise TyreDegradationError("History contains multiple stint identities.")

            if observation.compound != reference.compound:
                raise TyreDegradationError("History contains multiple compounds.")

            if observation.lap.session.session_type is not SessionType.RACE:
                raise TyreDegradationError("Feature history requires race observations.")

            reason = lap_exclusion_reason(
                observation.lap,
                self.eligibility,
            )

            if reason is not None:
                raise TyreDegradationError(f"Ineligible history observation: {reason.value}.")

        for previous, current in pairwise(history):
            lap_difference = current.lap_number - previous.lap_number

            age_difference = current.tyre_age_laps - previous.tyre_age_laps

            if lap_difference <= 0:
                raise TyreDegradationError("History laps must be unique and chronological.")

            if age_difference != lap_difference:
                raise TyreDegradationError("History tyre age progression is inconsistent.")

            if current.completed_at_seconds <= previous.completed_at_seconds:
                raise TyreDegradationError("History completion times are not chronological.")

    @staticmethod
    def _consecutive_history(
        history: tuple[TyreStintObservation, ...],
    ) -> tuple[TyreStintObservation, ...]:
        start = len(history) - 1

        while start > 0:
            previous = history[start - 1]
            current = history[start]

            if current.lap_number != previous.lap_number + 1:
                break

            start -= 1

        return history[start:]

    def build_from_history(
        self,
        history: tuple[TyreStintObservation, ...],
    ) -> TyreFeatureRow:
        self._validate_history(history)

        if len(history) < self.config.minimum_history_laps:
            raise TyreDegradationError("Insufficient feature history.")

        reference = history[0]
        current = history[-1]

        consecutive = self._consecutive_history(history)

        times = [observation.lap_time_seconds for observation in consecutive]

        previous_time = times[-2] if len(times) >= 2 else None

        rolling_3 = times[-3:]
        rolling_5 = times[-5:]

        features = TyreFeatures(
            compound=current.compound,
            reference_tyre_age_laps=reference.tyre_age_laps,
            current_tyre_age_laps=current.tyre_age_laps,
            target_tyre_age_laps=current.tyre_age_laps + 1,
            reference_lap_time_seconds=reference.lap_time_seconds,
            current_lap_time_seconds=current.lap_time_seconds,
            previous_lap_time_seconds=previous_time,
            rolling_mean_3_seconds=fmean(rolling_3),
            rolling_mean_5_seconds=fmean(rolling_5),
            rolling_std_5_seconds=pstdev(rolling_5),
            observed_history_laps=len(history),
            consecutive_history_laps=len(consecutive),
            current_race_lap=current.lap_number,
            target_race_lap=current.lap_number + 1,
            current_position=current.lap.position,
            session_elapsed_seconds=current.completed_at_seconds,
        )

        return TyreFeatureRow(
            identity=current.identity,
            reference_race_lap=reference.lap_number,
            reference_completed_at_seconds=(reference.completed_at_seconds),
            prediction_at_seconds=current.completed_at_seconds,
            features=features,
        )

    @staticmethod
    def _pace_observation(
        reference: TyreStintObservation,
        current: TyreStintObservation,
    ) -> TyrePaceObservation:
        return TyrePaceObservation(
            identity=current.identity,
            compound=current.compound,
            reference_race_lap=reference.lap_number,
            race_lap=current.lap_number,
            reference_age_laps=reference.tyre_age_laps,
            tyre_age_laps=current.tyre_age_laps,
            reference_lap_time_seconds=reference.lap_time_seconds,
            lap_time_seconds=current.lap_time_seconds,
            reference_completed_at_seconds=(reference.completed_at_seconds),
            completed_at_seconds=current.completed_at_seconds,
        )

    def build(
        self,
        dataset: TyreStintDataset,
    ) -> TyreFeatureDataset:
        if dataset.configuration_fingerprint != self.eligibility.fingerprint:
            raise TyreDegradationError("Extraction and feature eligibility configurations differ.")

        pace_observations: list[TyrePaceObservation] = []
        feature_rows: list[TyreFeatureRow] = []
        training_rows: list[TyreTrainingRow] = []

        for stint in dataset.stints:
            observations = stint.observations

            self._validate_history(observations)

            reference = observations[0]

            for index, current in enumerate(observations):
                pace_observations.append(
                    self._pace_observation(
                        reference,
                        current,
                    )
                )

                history = observations[: index + 1]

                if len(history) < self.config.minimum_history_laps:
                    continue

                feature = self.build_from_history(history)

                feature_rows.append(feature)

                if index + 1 >= len(observations):
                    continue

                target = observations[index + 1]

                if target.lap_number != current.lap_number + 1:
                    continue

                if target.tyre_age_laps != current.tyre_age_laps + 1:
                    raise TyreDegradationError("Next-lap target tyre age is inconsistent.")

                training_rows.append(
                    TyreTrainingRow(
                        feature_row=feature,
                        target_lap_time_seconds=target.lap_time_seconds,
                        target_completed_at_seconds=(target.completed_at_seconds),
                    )
                )

        return TyreFeatureDataset(
            source_dataset_fingerprint=(dataset.source_dataset_fingerprint),
            extraction_fingerprint=dataset.fingerprint,
            configuration_fingerprint=self.config.fingerprint,
            observations=tuple(
                sorted(
                    pace_observations,
                    key=lambda row: row.row_key,
                )
            ),
            feature_rows=tuple(
                sorted(
                    feature_rows,
                    key=lambda row: row.row_key,
                )
            ),
            training_rows=tuple(
                sorted(
                    training_rows,
                    key=lambda row: row.feature_row.row_key,
                )
            ),
        )
