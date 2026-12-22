"""Estimate compound pace offsets from matched historical observations."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetConfig,
    TyreCompoundOffsetEstimate,
    TyreCompoundOffsetResult,
    TyreCompoundOffsetStatus,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
    AdjustedTyreObservation,
    TyreContextConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    validate_finite_number,
)


@dataclass(frozen=True, slots=True)
class MatchedCompoundPair:
    baseline: AdjustedTyreObservation
    scenario: AdjustedTyreObservation

    adjusted_difference_seconds: float

    def __post_init__(self) -> None:
        baseline = self.baseline.observation
        scenario = self.scenario.observation

        if baseline.identity.race_key != scenario.identity.race_key:
            raise TyreDegradationError("Matched race mismatch.")

        if baseline.identity.driver_id != scenario.identity.driver_id:
            raise TyreDegradationError("Matched driver mismatch.")

        if baseline.compound == scenario.compound:
            raise TyreDegradationError("Matched compounds must differ.")

        if baseline.tyre_age_laps != scenario.tyre_age_laps:
            raise TyreDegradationError("Matched tyre ages must agree.")

        validate_finite_number(
            "adjusted_difference_seconds",
            self.adjusted_difference_seconds,
        )


class TyreCompoundOffsetModel:
    """Research-only matched observational compound estimator."""

    def __init__(
        self,
        config: TyreCompoundOffsetConfig | None = None,
        *,
        context_config: TyreContextConfig | None = None,
    ) -> None:
        self.configuration = config if config is not None else TyreCompoundOffsetConfig()

        self.context_configuration = (
            context_config if context_config is not None else TyreContextConfig()
        )

    def match(
        self,
        dataset: AdjustedTyreDataset,
        compound: TyreDegradationCompound,
    ) -> tuple[MatchedCompoundPair, ...]:
        config = self.configuration
        context = self.context_configuration

        if dataset.configuration_fingerprint != context.fingerprint:
            raise TyreDegradationError("Compound offset context configuration mismatch.")

        if compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported compound.")

        if compound == config.reference_compound:
            return ()

        groups: dict[
            tuple[int, int, str],
            list[AdjustedTyreObservation],
        ] = defaultdict(list)

        for row in dataset.observations:
            observation = row.observation

            if observation.tyre_age_laps != config.reference_age_laps:
                continue

            if observation.compound not in (
                config.reference_compound,
                compound,
            ):
                continue

            season, round_number = observation.identity.race_key

            key = (
                season,
                round_number,
                observation.identity.driver_id,
            )

            groups[key].append(row)

        pairs: list[MatchedCompoundPair] = []

        for key in sorted(groups):
            rows = groups[key]

            baselines = [
                row for row in rows if row.observation.compound == config.reference_compound
            ]

            scenarios = [row for row in rows if row.observation.compound == compound]

            candidates: list[tuple[int, int, int]] = []

            for baseline_index, baseline in enumerate(baselines):
                for scenario_index, scenario in enumerate(scenarios):
                    distance = abs(scenario.observation.race_lap - baseline.observation.race_lap)

                    if distance <= config.maximum_race_lap_distance:
                        candidates.append(
                            (
                                distance,
                                baseline_index,
                                scenario_index,
                            )
                        )

            used_baselines: set[int] = set()
            used_scenarios: set[int] = set()

            for _, baseline_index, scenario_index in sorted(candidates):
                if baseline_index in used_baselines or scenario_index in used_scenarios:
                    continue

                baseline = baselines[baseline_index]
                scenario = scenarios[scenario_index]

                lap_difference = scenario.observation.race_lap - baseline.observation.race_lap

                fuel_change = (
                    -context.fuel_effect_seconds_per_lap * lap_difference
                    if context.enable_fuel_adjustment
                    else 0.0
                )

                track_change = (
                    context.track_evolution_seconds_per_lap * lap_difference
                    if context.enable_track_adjustment
                    else 0.0
                )

                context_change = fuel_change + track_change

                if abs(context_change) > context.maximum_absolute_adjustment_seconds:
                    continue

                difference = (
                    scenario.observation.lap_time_seconds
                    - baseline.observation.lap_time_seconds
                    - context_change
                )

                pairs.append(
                    MatchedCompoundPair(
                        baseline=baseline,
                        scenario=scenario,
                        adjusted_difference_seconds=difference,
                    )
                )

                used_baselines.add(baseline_index)
                used_scenarios.add(scenario_index)

        return tuple(pairs)

    def fit(
        self,
        dataset: AdjustedTyreDataset,
    ) -> TyreCompoundOffsetResult:
        config = self.configuration

        if dataset.configuration_fingerprint != self.context_configuration.fingerprint:
            raise TyreDegradationError("Compound offset context configuration mismatch.")

        estimates: list[TyreCompoundOffsetEstimate] = []

        for compound in sorted(
            DRY_TYRE_COMPOUNDS,
            key=lambda item: item.value,
        ):
            if compound == config.reference_compound:
                estimates.append(
                    TyreCompoundOffsetEstimate(
                        compound=compound,
                        status=TyreCompoundOffsetStatus.REFERENCE,
                        offset_seconds=0.0,
                        matched_races=0,
                        matched_drivers=0,
                        matched_pairs=0,
                    )
                )

                continue

            pairs = self.match(dataset, compound)

            race_values: dict[
                tuple[int, int],
                list[float],
            ] = defaultdict(list)

            drivers: set[str] = set()

            for pair in pairs:
                identity = pair.baseline.observation.identity

                race_values[identity.race_key].append(pair.adjusted_difference_seconds)

                drivers.add(identity.driver_id)

            supported = (
                len(race_values) >= config.minimum_matched_races
                and len(drivers) >= config.minimum_matched_drivers
                and len(pairs) >= config.minimum_matched_pairs
            )

            offset: float | None = None

            status = TyreCompoundOffsetStatus.INSUFFICIENT_EVIDENCE

            if supported:
                candidate = float(median(median(values) for values in race_values.values()))

                if abs(candidate) <= config.maximum_absolute_offset_seconds:
                    offset = candidate
                    status = TyreCompoundOffsetStatus.ESTIMATED

            estimates.append(
                TyreCompoundOffsetEstimate(
                    compound=compound,
                    status=status,
                    offset_seconds=offset,
                    matched_races=len(race_values),
                    matched_drivers=len(drivers),
                    matched_pairs=len(pairs),
                )
            )

        return TyreCompoundOffsetResult(
            configuration=config,
            adjusted_dataset_fingerprint=dataset.fingerprint,
            context_configuration_fingerprint=(dataset.configuration_fingerprint),
            estimates=tuple(estimates),
        )
