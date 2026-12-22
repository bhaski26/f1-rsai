from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field
from statistics import mean, median, pstdev

from f1_rsai.data.canonical_race import (
    CanonicalRaceLap,
    CanonicalWeatherObservation,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_quality import (
    CanonicalRaceQualityValidator,
    is_clean_timed_lap,
)
from f1_rsai.data.canonical_race_store import (
    canonical_multi_race_fingerprint,
    canonical_race_fingerprint,
)
from f1_rsai.data.race_context_contract import (
    RaceContextFeatureDataset,
    RaceContextFeatureRow,
    RaceContextFeatures,
    RaceContextTrainingDataset,
    RaceContextTrainingRow,
)


class RaceContextFeatureError(ValueError):
    """Race-context feature construction failure."""


@dataclass(frozen=True, slots=True)
class RaceContextFeatureConfig:
    maximum_weather_age_seconds: float = 180.0
    require_clean_source_lap: bool = True
    require_clean_target_lap: bool = True

    def __post_init__(self) -> None:
        age = self.maximum_weather_age_seconds

        if (
            isinstance(age, bool)
            or not isinstance(age, (int, float))
            or not math.isfinite(age)
            or age < 0
        ):
            raise ValueError("Invalid maximum weather age.")

        if type(self.require_clean_source_lap) is not bool:
            raise TypeError("require_clean_source_lap must be Boolean.")

        if type(self.require_clean_target_lap) is not bool:
            raise TypeError("require_clean_target_lap must be Boolean.")


@dataclass(slots=True)
class _DriverState:
    previous_lap: CanonicalRaceLap | None = None

    timed_history: deque[float] = field(default_factory=lambda: deque(maxlen=5))

    consecutive_history_laps: int = 0
    personal_best: float | None = None

    observed_stint_number: int | None = None
    observed_stint_laps: int = 0

    observed_pit_entries: int = 0
    last_pit_entry_lap: int | None = None


class _WeatherLookup:
    def __init__(
        self,
        observations: tuple[
            CanonicalWeatherObservation,
            ...,
        ],
        maximum_age: float,
    ) -> None:
        self.observations = tuple(
            sorted(
                observations,
                key=lambda item: item.observation_seconds,
            )
        )

        self.timestamps = tuple(item.observation_seconds for item in self.observations)

        self.maximum_age = maximum_age

    def lookup(
        self,
        prediction_at: float,
    ) -> CanonicalWeatherObservation | None:
        index = (
            bisect_right(
                self.timestamps,
                prediction_at,
            )
            - 1
        )

        if index < 0:
            return None

        observation = self.observations[index]

        age = prediction_at - observation.observation_seconds

        if age > self.maximum_age:
            return None

        return observation


def _track_flags(
    track_status: str | None,
) -> dict[str, bool]:
    status = track_status or ""

    known_codes = {"1", "2", "4", "5", "6", "7"}

    return {
        "track_status_green": status == "1",
        "track_status_yellow": "2" in status,
        "track_status_safety_car": "4" in status,
        "track_status_virtual_safety_car": ("6" in status or "7" in status),
        "track_status_red": "5" in status,
        "track_status_unknown": (not status or bool(set(status) - known_codes)),
    }


def _timed_lap(
    lap: CanonicalRaceLap,
) -> bool:
    return (
        lap.lap_time_seconds is not None
        and lap.lap_end_seconds is not None
        and lap.is_deleted is not True
    )


def _consecutive(
    previous: CanonicalRaceLap | None,
    current: CanonicalRaceLap,
) -> bool:
    return previous is not None and current.lap_number == previous.lap_number + 1


def _eligible(
    lap: CanonicalRaceLap,
    *,
    require_clean: bool,
) -> bool:
    if not _timed_lap(lap):
        return False

    if require_clean:
        return is_clean_timed_lap(lap)

    return True


def _weather_features(
    observation: CanonicalWeatherObservation | None,
    prediction_at: float,
) -> dict[str, float | bool | None]:
    if observation is None:
        return {
            "air_temperature_celsius": None,
            "track_temperature_celsius": None,
            "humidity_percent": None,
            "pressure_hpa": None,
            "rainfall": None,
            "wind_speed_mps": None,
            "wind_direction_sin": None,
            "wind_direction_cos": None,
            "weather_age_seconds": None,
        }

    direction = observation.wind_direction_degrees

    radians = math.radians(direction) if direction is not None else None

    return {
        "air_temperature_celsius": (observation.air_temperature_celsius),
        "track_temperature_celsius": (observation.track_temperature_celsius),
        "humidity_percent": observation.humidity_percent,
        "pressure_hpa": observation.pressure_hpa,
        "rainfall": observation.rainfall,
        "wind_speed_mps": observation.wind_speed_mps,
        "wind_direction_sin": (math.sin(radians) if radians is not None else None),
        "wind_direction_cos": (math.cos(radians) if radians is not None else None),
        "weather_age_seconds": (prediction_at - observation.observation_seconds),
    }


class RaceContextFeatureBuilder:
    """Construct next-lap features using observed race history."""

    def __init__(
        self,
        config: RaceContextFeatureConfig | None = None,
    ) -> None:
        self.config = config or RaceContextFeatureConfig()
        self.validator = CanonicalRaceQualityValidator()

    def _validate_dataset(
        self,
        dataset: CanonicalRaceDataset,
    ) -> None:
        report = self.validator.validate(dataset)

        if not report.structurally_valid:
            codes = [issue.code for issue in report.issues if issue.severity.value == "error"]

            raise RaceContextFeatureError("Invalid canonical race dataset: " + ", ".join(codes))

    def _update_state(
        self,
        state: _DriverState,
        lap: CanonicalRaceLap,
    ) -> None:
        previous = state.previous_lap

        consecutive = _consecutive(
            previous,
            lap,
        )

        if not consecutive:
            state.timed_history.clear()
            state.consecutive_history_laps = 0

        if (
            lap.stint_number is not None
            and consecutive
            and lap.stint_number == state.observed_stint_number
        ):
            state.observed_stint_laps += 1

        elif lap.stint_number is not None:
            state.observed_stint_number = lap.stint_number
            state.observed_stint_laps = 1

        else:
            state.observed_stint_number = None
            state.observed_stint_laps = 0

        if (
            lap.pit_in_seconds is not None
            and lap.lap_end_seconds is not None
            and lap.pit_in_seconds <= lap.lap_end_seconds
        ):
            state.observed_pit_entries += 1
            state.last_pit_entry_lap = lap.lap_number

        eligible = _eligible(
            lap,
            require_clean=self.config.require_clean_source_lap,
        )

        if not eligible:
            state.timed_history.clear()
            state.consecutive_history_laps = 0
            return

        lap_time = lap.lap_time_seconds

        if lap_time is None:
            raise RaceContextFeatureError("Eligible lap has no timing value.")

        state.timed_history.append(lap_time)
        state.consecutive_history_laps += 1

        if state.personal_best is None or lap_time < state.personal_best:
            state.personal_best = lap_time

    def _make_row(
        self,
        dataset: CanonicalRaceDataset,
        lap: CanonicalRaceLap,
        state: _DriverState,
        weather: _WeatherLookup,
    ) -> RaceContextFeatureRow:
        lap_time = lap.lap_time_seconds
        prediction_at = lap.lap_end_seconds
        personal_best = state.personal_best

        if lap_time is None or prediction_at is None or personal_best is None:
            raise RaceContextFeatureError("Missing required prediction context.")

        previous = state.previous_lap

        consecutive = _consecutive(
            previous,
            lap,
        )

        history = list(state.timed_history)

        previous_time = history[-2] if len(history) >= 2 else None

        previous_position = previous.position if previous is not None and consecutive else None

        positions_gained = (
            previous_position - lap.position
            if previous_position is not None and lap.position is not None
            else None
        )

        previous_pit_lap = previous.is_pit_lap if previous is not None and consecutive else None

        laps_since_pit_entry = (
            lap.lap_number - state.last_pit_entry_lap
            if state.last_pit_entry_lap is not None
            else None
        )

        scheduled_laps = dataset.metadata.scheduled_laps

        scheduled_progress = (
            min(lap.lap_number / scheduled_laps, 1.0) if scheduled_laps is not None else None
        )

        observation = weather.lookup(prediction_at)

        weather_values = _weather_features(
            observation,
            prediction_at,
        )

        flags = _track_flags(lap.track_status)

        payload = {
            "lap_number": lap.lap_number,
            "current_lap_time_seconds": lap_time,
            "previous_lap_time_seconds": previous_time,
            "lap_time_delta_seconds": (
                lap_time - previous_time if previous_time is not None else None
            ),
            "rolling_mean_3": (mean(history[-3:]) if len(history) >= 3 else None),
            "rolling_mean_5": (mean(history) if len(history) >= 5 else None),
            "rolling_median_5": (median(history) if len(history) >= 5 else None),
            "rolling_std_5": (pstdev(history) if len(history) >= 5 else None),
            "personal_best_so_far": personal_best,
            "delta_to_person_best": (lap_time - personal_best),
            "consecutive_history_laps": (state.consecutive_history_laps),
            "current_position": lap.position,
            "previous_position": previous_position,
            "positions_gained": positions_gained,
            "stint_number": lap.stint_number,
            "tyre_age_laps": lap.tyre_age_laps,
            "observed_stint_laps": (
                state.observed_stint_laps if state.observed_stint_laps > 0 else None
            ),
            "compound": lap.compound,
            "fresh_tyre": lap.fresh_tyre,
            "current_pit_lap": lap.is_pit_lap,
            "previous_pit_lap": previous_pit_lap,
            "observed_pit_entries": (state.observed_pit_entries),
            "laps_since_pit_entry": laps_since_pit_entry,
            "session_elapsed_seconds": prediction_at,
            "scheduled_race_progress": scheduled_progress,
            **weather_values,
            **flags,
        }

        features = RaceContextFeatures.model_validate(payload)

        return RaceContextFeatureRow(
            session=dataset.session,
            driver_id=lap.driver_id,
            feature_lap_number=lap.lap_number,
            target_lap_number=lap.lap_number + 1,
            prediction_at_seconds=prediction_at,
            features=features,
        )

    def _build_rows(
        self,
        dataset: CanonicalRaceDataset,
    ) -> tuple[RaceContextFeatureRow, ...]:
        self._validate_dataset(dataset)

        weather = _WeatherLookup(
            dataset.weather,
            self.config.maximum_weather_age_seconds,
        )

        groups: dict[
            str,
            list[CanonicalRaceLap],
        ] = defaultdict(list)

        for lap in dataset.laps:
            groups[lap.driver_id].append(lap)

        rows: list[RaceContextFeatureRow] = []

        for _, group in sorted(groups.items()):
            state = _DriverState()

            ordered = sorted(
                group,
                key=lambda lap: lap.lap_number,
            )

            for lap in ordered:
                self._update_state(
                    state,
                    lap,
                )

                if _eligible(
                    lap,
                    require_clean=(self.config.require_clean_source_lap),
                ):
                    rows.append(
                        self._make_row(
                            dataset,
                            lap,
                            state,
                            weather,
                        )
                    )

                state.previous_lap = lap

        return tuple(rows)

    def build_features(
        self,
        dataset: CanonicalRaceDataset,
    ) -> RaceContextFeatureDataset:
        return RaceContextFeatureDataset(
            source_dataset_fingerprint=(canonical_race_fingerprint(dataset)),
            rows=self._build_rows(dataset),
        )

    def build_training(
        self,
        dataset: CanonicalRaceDataset,
    ) -> RaceContextTrainingDataset:
        features = self.build_features(dataset)

        targets = {(lap.driver_id, lap.lap_number): lap for lap in dataset.laps}

        rows: list[RaceContextTrainingRow] = []

        for row in features.rows:
            target = targets.get(
                (
                    row.driver_id,
                    row.target_lap_number,
                )
            )

            if target is None:
                continue

            if not _eligible(
                target,
                require_clean=(self.config.require_clean_target_lap),
            ):
                continue

            target_time = target.lap_time_seconds
            target_end = target.lap_end_seconds

            if target_time is None or target_end is None:
                continue

            if target_end <= row.prediction_at_seconds:
                raise RaceContextFeatureError("Target completion precedes prediction.")

            rows.append(
                RaceContextTrainingRow(
                    feature_row=row,
                    target_lap_time_seconds=target_time,
                    target_completed_at_seconds=target_end,
                )
            )

        return RaceContextTrainingDataset(
            source_dataset_fingerprint=(features.source_dataset_fingerprint),
            rows=tuple(rows),
        )

    def build_multi_race_features(
        self,
        dataset: CanonicalMultiRaceDataset,
    ) -> RaceContextFeatureDataset:
        rows = tuple(
            row for race in dataset.chronological_sessions() for row in self._build_rows(race)
        )

        return RaceContextFeatureDataset(
            source_dataset_fingerprint=(canonical_multi_race_fingerprint(dataset)),
            rows=rows,
        )

    def build_multi_race_training(
        self,
        dataset: CanonicalMultiRaceDataset,
    ) -> RaceContextTrainingDataset:
        rows = tuple(
            row
            for race in dataset.chronological_sessions()
            for row in self.build_training(race).rows
        )

        return RaceContextTrainingDataset(
            source_dataset_fingerprint=(canonical_multi_race_fingerprint(dataset)),
            rows=rows,
        )
