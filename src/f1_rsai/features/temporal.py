from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from f1_rsai.data.canonical import CanonicalLapRecord
from f1_rsai.features.chronology import (
    group_chronological_observations,
)
from f1_rsai.features.eligibility import (
    is_observation_eligible,
    is_valid_lap_time,
)
from f1_rsai.features.readiness import ModelingReadinessConfig
from f1_rsai.features.schemas import (
    NextLapTarget,
    RacePaceFeatureRecord,
    RacePaceTrainingRecord,
)


@dataclass(frozen=True, slots=True)
class _HistoricalFeatures:
    """Historical features available after a completed lap."""

    current_lap_time_seconds: float
    previous_lap_time_seconds: float | None
    lap_time_delta_seconds: float | None

    rolling_mean_3: float | None
    rolling_mean_5: float | None
    rolling_median_5: float | None
    rolling_std_5: float | None

    current_position: int | None
    previous_position: int | None
    positions_gained: int | None

    consecutive_history_laps: int


@dataclass(frozen=True, slots=True)
class _HistoricalObservation:
    """Minimal observation required for historical calculations."""

    lap_number: int
    lap_time_seconds: float
    position: int | None


class _HistoricalState:
    """Maintain bounded consecutive history for one race-driver.

    The caller is responsible for observation eligibility and
    race-driver isolation.

    Observations must be supplied in strictly increasing lap order.
    Non-consecutive observations require an explicit history reset.
    """

    def __init__(self) -> None:
        self._history: deque[_HistoricalObservation] = deque(
            maxlen=5,
        )

        self._consecutive_history_laps = 0

    def reset(self) -> None:
        """Clear consecutive historical observations."""

        self._history.clear()

        self._consecutive_history_laps = 0

    def observe(
        self,
        record: CanonicalLapRecord,
    ) -> _HistoricalFeatures:
        """Update history and calculate current historical features."""

        lap_time = record.lap_time_seconds

        if lap_time is None or not is_valid_lap_time(lap_time):
            raise ValueError("Historical observations require a finite " "positive lap time.")

        previous = self._history[-1] if self._history else None

        if previous is not None and record.lap_number != previous.lap_number + 1:
            raise ValueError(
                "Historical observations must be consecutive. "
                "Reset history before observing a non-consecutive lap."
            )

        previous_lap_time = previous.lap_time_seconds if previous is not None else None

        previous_position = previous.position if previous is not None else None

        lap_time_delta = lap_time - previous_lap_time if previous_lap_time is not None else None

        positions_gained = (
            previous_position - record.position
            if previous_position is not None and record.position is not None
            else None
        )

        self._history.append(
            _HistoricalObservation(
                lap_number=record.lap_number,
                lap_time_seconds=lap_time,
                position=record.position,
            )
        )

        self._consecutive_history_laps += 1

        lap_times = [observation.lap_time_seconds for observation in self._history]

        rolling_mean_3: float | None = None

        rolling_mean_5: float | None = None

        rolling_median_5: float | None = None

        rolling_std_5: float | None = None

        if len(lap_times) >= 3:
            rolling_mean_3 = statistics.mean(lap_times[-3:])

        if len(lap_times) == 5:
            rolling_mean_5 = statistics.mean(lap_times)

            rolling_median_5 = statistics.median(lap_times)

            rolling_std_5 = statistics.pstdev(lap_times)

        return _HistoricalFeatures(
            current_lap_time_seconds=lap_time,
            previous_lap_time_seconds=previous_lap_time,
            lap_time_delta_seconds=lap_time_delta,
            rolling_mean_3=rolling_mean_3,
            rolling_mean_5=rolling_mean_5,
            rolling_median_5=rolling_median_5,
            rolling_std_5=rolling_std_5,
            current_position=record.position,
            previous_position=previous_position,
            positions_gained=positions_gained,
            consecutive_history_laps=(self._consecutive_history_laps),
        )


@dataclass(frozen=True, slots=True)
class _PersonalBestFeatures:
    """Personal-best features available after a completed lap."""

    personal_best_so_far: float
    delta_to_personal_best: float


class _PersonalBestState:
    """Track the fastest eligible lap for one race-driver.

    The caller is responsible for observation eligibility and
    race-driver isolation.

    Observations must be supplied in strictly increasing lap order,
    but they do not need to be consecutive.

    Personal-best history is preserved across missing and
    ineligible observations.
    """

    def __init__(self) -> None:
        self._personal_best: float | None = None
        self._last_lap_number: int | None = None

    def observe(
        self,
        record: CanonicalLapRecord,
    ) -> _PersonalBestFeatures:
        """Update the running personal best using an eligible lap."""

        lap_time = record.lap_time_seconds

        if lap_time is None or not is_valid_lap_time(lap_time):
            raise ValueError("Personal-best observations require a finite " "positive lap time.")

        if self._last_lap_number is not None and record.lap_number <= self._last_lap_number:
            raise ValueError(
                "Personal-best observations must be supplied " "in strictly increasing lap order."
            )

        personal_best = (
            lap_time if self._personal_best is None else min(self._personal_best, lap_time)
        )

        delta_to_personal_best = lap_time - personal_best

        self._personal_best = personal_best
        self._last_lap_number = record.lap_number

        return _PersonalBestFeatures(
            personal_best_so_far=personal_best,
            delta_to_personal_best=delta_to_personal_best,
        )


class RacePaceFeatureGenerator:
    """Generate causal race pace features from canonical lap records.

    Features describe information available after an eligible
    completed lap.

    Observations are grouped independently by season, race, and
    driver, then processed in chronological lap order.

    Missing, invalid, ambiguous, and rejected observations interrupt
    consecutive historical features but do not erase previously
    established personal-best values.

    Feature generation does not require future observations.
    Supervised training record generation associates eligible
    features with their immediately following eligible lap.
    """

    def __init__(
        self,
        config: ModelingReadinessConfig | None = None,
    ) -> None:
        """Initialize the shared observation eligibility policy."""

        self._config = config if config is not None else ModelingReadinessConfig()

    def generate_features(
        self,
        records: Sequence[CanonicalLapRecord],
    ) -> list[RacePaceFeatureRecord]:
        """Generate validated features for eligible observations.

        Results are ordered by season, race round, driver ID,
        and lap number.

        Each invocation uses independent temporal state.

        Duplicate logical lap keys are rejected without selecting
        an arbitrary observation.

        Missing lap numbers and ineligible observations reset
        consecutive history while preserving the running personal
        best for the current race-driver group.

        The input sequence and canonical observations are not
        modified.
        """

        features: list[RacePaceFeatureRecord] = []

        groups = group_chronological_observations(records)

        for group in groups:
            historical_state = _HistoricalState()

            personal_best_state = _PersonalBestState()

            previous_eligible_lap_number: int | None = None

            for lap in group.laps:
                if not is_observation_eligible(
                    records=lap.observations,
                    accepted_quality_flags=(self._config.accepted_quality_flags),
                ):
                    historical_state.reset()

                    previous_eligible_lap_number = None

                    continue

                record = lap.observations[0]

                if (
                    previous_eligible_lap_number is not None
                    and record.lap_number != previous_eligible_lap_number + 1
                ):
                    historical_state.reset()

                historical = historical_state.observe(record)

                personal_best = personal_best_state.observe(record)

                feature = RacePaceFeatureRecord(
                    season=record.season,
                    round=record.round,
                    driver_id=record.driver_id,
                    lap_number=record.lap_number,
                    current_lap_time_seconds=(historical.current_lap_time_seconds),
                    previous_lap_time_seconds=(historical.previous_lap_time_seconds),
                    lap_time_delta_seconds=(historical.lap_time_delta_seconds),
                    rolling_mean_3=(historical.rolling_mean_3),
                    rolling_mean_5=(historical.rolling_mean_5),
                    rolling_median_5=(historical.rolling_median_5),
                    rolling_std_5=(historical.rolling_std_5),
                    personal_best_so_far=(personal_best.personal_best_so_far),
                    delta_to_personal_best=(personal_best.delta_to_personal_best),
                    current_position=(historical.current_position),
                    previous_position=(historical.previous_position),
                    positions_gained=(historical.positions_gained),
                    consecutive_history_laps=(historical.consecutive_history_laps),
                    source=record.source,
                    source_record_id=record.source_record_id,
                    retrieved_at=record.retrieved_at,
                    quality_flag=record.quality_flag,
                )

                features.append(feature)

                previous_eligible_lap_number = record.lap_number

        return features

    def generate_training_records(
        self,
        records: Sequence[CanonicalLapRecord],
    ) -> list[RacePaceTrainingRecord]:
        """Generate supervised next-lap prediction records.

        Predictor features are generated using the same causal
        feature generation method used for inference.

        A training record is produced only when the current
        observation and its immediately following lap are both
        eligible under the configured quality policy.

        Missing, invalid, ambiguous, and rejected target
        observations do not produce supervised training records.

        Features and targets retain separate source provenance.

        Results are ordered by season, race round, driver ID,
        and feature lap number.

        The input sequence and canonical observations are not
        modified.
        """

        features = self.generate_features(records)

        eligible_observations: dict[
            tuple[int, int, str, int],
            CanonicalLapRecord,
        ] = {}

        groups = group_chronological_observations(records)

        for group in groups:
            for lap in group.laps:
                if not is_observation_eligible(
                    records=lap.observations,
                    accepted_quality_flags=(self._config.accepted_quality_flags),
                ):
                    continue

                record = lap.observations[0]

                key = (
                    record.season,
                    record.round,
                    record.driver_id,
                    record.lap_number,
                )

                eligible_observations[key] = record

        training_records: list[RacePaceTrainingRecord] = []

        for feature in features:
            target_key = (
                feature.season,
                feature.round,
                feature.driver_id,
                feature.lap_number + 1,
            )

            target_record = eligible_observations.get(target_key)

            if target_record is None:
                continue

            target_lap_time = target_record.lap_time_seconds

            if target_lap_time is None:
                raise RuntimeError("Eligible target observation has " "no lap time.")

            target = NextLapTarget(
                season=target_record.season,
                round=target_record.round,
                driver_id=target_record.driver_id,
                target_lap_number=(target_record.lap_number),
                target_lap_time_seconds=target_lap_time,
                source=target_record.source,
                source_record_id=(target_record.source_record_id),
                retrieved_at=target_record.retrieved_at,
                quality_flag=target_record.quality_flag,
            )

            training_record = RacePaceTrainingRecord(
                features=feature,
                target=target,
            )

            training_records.append(training_record)

        return training_records
