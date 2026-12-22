from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

from pydantic import ValidationError

from f1_rsai.data.canonical_race import (
    CanonicalRaceLap,
    CanonicalTyreStint,
    RaceDataQuality,
    SessionType,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    canonical_multi_race_fingerprint,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreStintIdentity,
)
from f1_rsai.modeling.tyre_stint_contract import (
    ExtractedTyreStint,
    TyreLapExclusion,
    TyreLapExclusionReason,
    TyreStintDataset,
    TyreStintExclusion,
    TyreStintExclusionReason,
    TyreStintExtractionConfig,
    TyreStintObservation,
)

StintKey = tuple[str, int]


def lap_exclusion_reason(
    lap: CanonicalRaceLap,
    config: TyreStintExtractionConfig,
) -> TyreLapExclusionReason | None:
    if lap.stint_number is None:
        return TyreLapExclusionReason.MISSING_STINT

    compound = TyreDegradationCompound(lap.compound.value)

    if compound is TyreDegradationCompound.UNKNOWN:
        return TyreLapExclusionReason.UNKNOWN_COMPOUND

    if compound not in config.eligible_compounds:
        return TyreLapExclusionReason.INELIGIBLE_COMPOUND

    if lap.tyre_age_laps is None:
        return TyreLapExclusionReason.MISSING_TYRE_AGE

    if lap.lap_time_seconds is None:
        return TyreLapExclusionReason.MISSING_LAP_TIME

    if lap.lap_end_seconds is None:
        return TyreLapExclusionReason.MISSING_COMPLETION_TIME

    if lap.is_deleted is True:
        return TyreLapExclusionReason.DELETED_LAP

    if lap.is_accurate is not True:
        return TyreLapExclusionReason.INACCURATE_LAP

    if lap.quality_flag is not RaceDataQuality.VALID:
        return TyreLapExclusionReason.INVALID_QUALITY

    if lap.is_pit_lap:
        return TyreLapExclusionReason.PIT_LAP

    if config.exclude_opening_race_lap and lap.lap_number == 1:
        return TyreLapExclusionReason.OPENING_RACE_LAP

    if config.require_green_track:
        status = lap.track_status

        if status is None or not status.strip():
            return TyreLapExclusionReason.UNKNOWN_TRACK_STATUS

        if status.strip() != "1":
            return TyreLapExclusionReason.NON_GREEN_TRACK

    return None


def _identity(
    stint: CanonicalTyreStint,
) -> TyreStintIdentity:
    return TyreStintIdentity(
        season=stint.session.race.season,
        round_number=stint.session.race.round_number,
        driver_id=stint.driver_id,
        stint_number=stint.stint_number,
    )


def _exclude_lap(
    lap: CanonicalRaceLap,
    reason: TyreLapExclusionReason,
) -> TyreLapExclusion:
    return TyreLapExclusion(
        season=lap.session.race.season,
        round_number=lap.session.race.round_number,
        driver_id=lap.driver_id,
        lap_number=lap.lap_number,
        stint_number=lap.stint_number,
        reason=reason,
    )


def _structure_reason(
    stint: CanonicalTyreStint,
    laps: tuple[CanonicalRaceLap, ...],
    config: TyreStintExtractionConfig,
) -> TyreStintExclusionReason | None:
    if not laps:
        return TyreStintExclusionReason.MISSING_LAPS

    compound = TyreDegradationCompound(stint.compound.value)

    if compound not in config.eligible_compounds:
        return TyreStintExclusionReason.INELIGIBLE_COMPOUND

    if laps[0].lap_number != stint.first_lap or laps[-1].lap_number != stint.last_lap:
        return TyreStintExclusionReason.INVALID_BOUNDARY

    for previous, current in pairwise(laps):
        if current.lap_number != previous.lap_number + 1:
            return TyreStintExclusionReason.NONCONSECUTIVE_LAPS

    if any(lap.compound != stint.compound for lap in laps):
        return TyreStintExclusionReason.INCONSISTENT_COMPOUND

    known_ages = [
        (lap.lap_number, lap.tyre_age_laps) for lap in laps if lap.tyre_age_laps is not None
    ]

    for previous_age_record, current_age_record in pairwise(known_ages):
        previous_lap, previous_age = previous_age_record
        current_lap, current_age = current_age_record

        if current_age - previous_age != current_lap - previous_lap:
            return TyreStintExclusionReason.INCONSISTENT_TYRE_AGE

    if known_ages:
        known_lap, known_age = known_ages[0]

        if stint.initial_tyre_age_laps is not None:
            expected_age = stint.initial_tyre_age_laps + known_lap - stint.first_lap

            if known_age != expected_age:
                return TyreStintExclusionReason.INCONSISTENT_TYRE_AGE

        if stint.final_tyre_age_laps is not None:
            expected_age = stint.final_tyre_age_laps - (stint.last_lap - known_lap)

            if known_age != expected_age:
                return TyreStintExclusionReason.INCONSISTENT_TYRE_AGE

    return None


class TyreStintExtractor:
    def __init__(
        self,
        config: TyreStintExtractionConfig | None = None,
    ) -> None:
        self.config = config or TyreStintExtractionConfig()

    def _extract_race(
        self,
        dataset: CanonicalRaceDataset,
    ) -> tuple[
        list[ExtractedTyreStint],
        list[TyreLapExclusion],
        list[TyreStintExclusion],
    ]:
        if dataset.session.session_type is not SessionType.RACE:
            raise TyreDegradationError("Tyre degradation extraction requires race sessions.")

        retained: list[ExtractedTyreStint] = []
        excluded_laps: list[TyreLapExclusion] = []
        excluded_stints: list[TyreStintExclusion] = []

        stint_records: dict[StintKey, CanonicalTyreStint] = {}

        for stint in dataset.tyre_stints:
            key = (stint.driver_id, stint.stint_number)

            if key in stint_records:
                raise TyreDegradationError(f"Duplicate canonical stint: {key}.")

            stint_records[key] = stint

        grouped_laps: dict[
            StintKey,
            list[CanonicalRaceLap],
        ] = defaultdict(list)

        seen_laps: set[tuple[str, int]] = set()

        for lap in dataset.laps:
            lap_key = (lap.driver_id, lap.lap_number)

            if lap_key in seen_laps:
                raise TyreDegradationError(f"Duplicate canonical lap: {lap_key}.")

            seen_laps.add(lap_key)

            if lap.stint_number is None:
                excluded_laps.append(
                    _exclude_lap(
                        lap,
                        TyreLapExclusionReason.MISSING_STINT,
                    )
                )
                continue

            key = (lap.driver_id, lap.stint_number)

            if key not in stint_records:
                excluded_laps.append(
                    _exclude_lap(
                        lap,
                        TyreLapExclusionReason.MISSING_STINT_RECORD,
                    )
                )
                continue

            grouped_laps[key].append(lap)

        for key, stint in sorted(stint_records.items()):
            identity = _identity(stint)

            laps = tuple(
                sorted(
                    grouped_laps.get(key, []),
                    key=lambda lap: lap.lap_number,
                )
            )

            structure_reason = _structure_reason(
                stint,
                laps,
                self.config,
            )

            if structure_reason is not None:
                excluded_stints.append(
                    TyreStintExclusion(
                        identity=identity,
                        reason=structure_reason,
                        observed_laps=len(laps),
                        eligible_laps=0,
                    )
                )

                for lap in laps:
                    reason = (
                        lap_exclusion_reason(lap, self.config)
                        or TyreLapExclusionReason.INVALID_STINT_STRUCTURE
                    )

                    if not stint.first_lap <= lap.lap_number <= stint.last_lap:
                        reason = TyreLapExclusionReason.OUTSIDE_STINT_BOUNDARY

                    elif lap.compound != stint.compound:
                        reason = TyreLapExclusionReason.COMPOUND_MISMATCH

                    excluded_laps.append(_exclude_lap(lap, reason))

                continue

            observations: list[TyreStintObservation] = []

            for lap in laps:
                eligibility_reason = lap_exclusion_reason(
                    lap,
                    self.config,
                )

                if eligibility_reason is not None:
                    excluded_laps.append(_exclude_lap(lap, eligibility_reason))
                    continue

                observations.append(
                    TyreStintObservation(
                        identity=identity,
                        lap=lap,
                    )
                )

            if len(observations) < self.config.minimum_eligible_laps:
                excluded_stints.append(
                    TyreStintExclusion(
                        identity=identity,
                        reason=(TyreStintExclusionReason.INSUFFICIENT_ELIGIBLE_LAPS),
                        observed_laps=len(laps),
                        eligible_laps=len(observations),
                    )
                )

                excluded_laps.extend(
                    _exclude_lap(
                        observation.lap,
                        TyreLapExclusionReason.INSUFFICIENT_STINT_LAPS,
                    )
                    for observation in observations
                )

                continue

            if any(
                current.completed_at_seconds <= previous.completed_at_seconds
                for previous, current in pairwise(observations)
            ):
                excluded_stints.append(
                    TyreStintExclusion(
                        identity=identity,
                        reason=(TyreStintExclusionReason.INVALID_BOUNDARY),
                        observed_laps=len(laps),
                        eligible_laps=len(observations),
                    )
                )

                excluded_laps.extend(
                    _exclude_lap(
                        observation.lap,
                        TyreLapExclusionReason.INVALID_STINT_STRUCTURE,
                    )
                    for observation in observations
                )

                continue

            retained.append(
                ExtractedTyreStint(
                    identity=identity,
                    compound=TyreDegradationCompound(stint.compound.value),
                    first_lap=stint.first_lap,
                    last_lap=stint.last_lap,
                    initial_tyre_age_laps=(stint.initial_tyre_age_laps),
                    final_tyre_age_laps=(stint.final_tyre_age_laps),
                    fresh_tyre=stint.fresh_tyre,
                    observations=tuple(observations),
                )
            )

        return retained, excluded_laps, excluded_stints

    def extract(
        self,
        dataset: CanonicalRaceDataset,
    ) -> TyreStintDataset:
        """Extract a single race through canonical validation."""

        try:
            collection = CanonicalMultiRaceDataset(races=(dataset,))
        except ValidationError as exc:
            message = str(exc)

            if "Duplicate lap identity:" in message:
                raise TyreDegradationError(f"Duplicate canonical lap: {message}") from exc

            if "Duplicate tyre stint identity:" in message:
                raise TyreDegradationError(f"Duplicate canonical stint: {message}") from exc

            raise TyreDegradationError(f"Invalid canonical race dataset: {message}") from exc

        return self.extract_multi_race(collection)

    def extract_multi_race(
        self,
        dataset: CanonicalMultiRaceDataset,
    ) -> TyreStintDataset:
        retained: list[ExtractedTyreStint] = []
        excluded_laps: list[TyreLapExclusion] = []
        excluded_stints: list[TyreStintExclusion] = []

        source_lap_count = 0
        source_stint_count = 0

        for race in dataset.races:
            source_lap_count += len(race.laps)
            source_stint_count += len(race.tyre_stints)

            race_stints, race_laps, race_exclusions = self._extract_race(race)

            retained.extend(race_stints)
            excluded_laps.extend(race_laps)
            excluded_stints.extend(race_exclusions)

        return TyreStintDataset(
            source_dataset_fingerprint=(canonical_multi_race_fingerprint(dataset)),
            configuration_fingerprint=self.config.fingerprint,
            source_lap_count=source_lap_count,
            source_stint_count=source_stint_count,
            stints=tuple(
                sorted(
                    retained,
                    key=lambda stint: stint.identity.stint_key,
                )
            ),
            excluded_laps=tuple(
                sorted(
                    excluded_laps,
                    key=lambda exclusion: exclusion.lap_key,
                )
            ),
            excluded_stints=tuple(
                sorted(
                    excluded_stints,
                    key=lambda exclusion: exclusion.identity.stint_key,
                )
            ),
        )
