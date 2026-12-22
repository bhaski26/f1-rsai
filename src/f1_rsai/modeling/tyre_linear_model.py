from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, sqrt
from statistics import median

from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
    AdjustedTyreObservation,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearExcludedObservation,
    TyreLinearExclusionReason,
    TyreLinearFitConfig,
    TyreLinearFitMethod,
    TyreLinearFitResult,
    TyreLinearFitSummary,
)

StintKey = tuple[int, int, str, int]


def huber_weight(
    residual_seconds: float,
    delta_seconds: float,
) -> float:
    validate_finite_number(
        "residual_seconds",
        residual_seconds,
    )

    validate_finite_number(
        "delta_seconds",
        delta_seconds,
    )

    if delta_seconds <= 0.0:
        raise TyreDegradationError("Huber delta must be positive.")

    magnitude = abs(residual_seconds)

    if magnitude <= delta_seconds:
        return 1.0

    return delta_seconds / magnitude


def weighted_linear_rate(
    ages: tuple[float, ...],
    targets: tuple[float, ...],
    weights: tuple[float, ...],
    *,
    maximum_rate: float,
) -> float:
    if not ages or not (len(ages) == len(targets) == len(weights)):
        raise TyreDegradationError("Invalid weighted fitting inventory.")

    validate_finite_number(
        "maximum_rate",
        maximum_rate,
    )

    if maximum_rate <= 0.0:
        raise TyreDegradationError("Maximum rate must be positive.")

    for age, target, weight in zip(
        ages,
        targets,
        weights,
        strict=True,
    ):
        validate_finite_number(
            "age",
            age,
            minimum=0.0,
        )

        validate_finite_number(
            "target",
            target,
        )

        validate_finite_number(
            "weight",
            weight,
            minimum=0.0,
        )

    denominator = fsum(
        weight * age * age
        for age, weight in zip(
            ages,
            weights,
            strict=True,
        )
    )

    if denominator <= 0.0:
        raise TyreDegradationError("Linear fitting has no positive age information.")

    numerator = fsum(
        weight * age * target
        for age, target, weight in zip(
            ages,
            targets,
            weights,
            strict=True,
        )
    )

    rate = numerator / denominator

    validate_finite_number(
        "unconstrained_rate",
        rate,
    )

    return min(maximum_rate, max(0.0, rate))


class TyreLinearModel:
    def __init__(
        self,
        config: TyreLinearFitConfig | None = None,
    ) -> None:
        self.config = config or TyreLinearFitConfig()

    def select_observations(
        self,
        dataset: AdjustedTyreDataset,
    ) -> tuple[
        tuple[AdjustedTyreObservation, ...],
        tuple[TyreLinearExcludedObservation, ...],
    ]:
        grouped: dict[
            StintKey,
            list[AdjustedTyreObservation],
        ] = defaultdict(list)

        for row in dataset.observations:
            grouped[row.observation.identity.stint_key].append(row)

        retained: list[AdjustedTyreObservation] = []
        excluded: list[TyreLinearExcludedObservation] = []

        for rows in grouped.values():
            reference = rows[0].observation

            typical_lap_time = median(row.observation.lap_time_seconds for row in rows)

            abnormal_reference = (
                abs(reference.reference_lap_time_seconds - typical_lap_time)
                > self.config.maximum_reference_deviation_seconds
            )

            candidates: list[AdjustedTyreObservation] = []

            for row in rows:
                reason: TyreLinearExclusionReason | None = None

                if abnormal_reference:
                    reason = TyreLinearExclusionReason.ABNORMAL_REFERENCE

                elif row.observation.age_since_reference == 0:
                    reason = TyreLinearExclusionReason.REFERENCE_OBSERVATION

                elif (
                    abs(row.adjusted_pace_change_seconds)
                    > self.config.maximum_absolute_pace_change_seconds
                ):
                    reason = TyreLinearExclusionReason.EXTREME_PACE_CHANGE

                if reason is None:
                    candidates.append(row)

                else:
                    excluded.append(
                        TyreLinearExcludedObservation(
                            row_key=row.row_key,
                            reason=reason,
                        )
                    )

            if len(candidates) < self.config.minimum_observations_per_stint:
                excluded.extend(
                    TyreLinearExcludedObservation(
                        row_key=row.row_key,
                        reason=(TyreLinearExclusionReason.INSUFFICIENT_STINT_OBSERVATIONS),
                    )
                    for row in candidates
                )

            else:
                retained.extend(candidates)

        return (
            tuple(
                sorted(
                    retained,
                    key=lambda row: row.row_key,
                )
            ),
            tuple(
                sorted(
                    excluded,
                    key=lambda row: row.row_key,
                )
            ),
        )

    def base_weights(
        self,
        rows: tuple[AdjustedTyreObservation, ...],
    ) -> tuple[float, ...]:
        stint_counts = Counter(row.observation.identity.stint_key for row in rows)

        weights = [
            (
                1.0 / stint_counts[row.observation.identity.stint_key]
                if self.config.stint_balanced_weights
                else 1.0
            )
            for row in rows
        ]

        if self.config.race_balanced_weights:
            race_totals: dict[
                tuple[int, int],
                float,
            ] = defaultdict(float)

            for row, weight in zip(
                rows,
                weights,
                strict=True,
            ):
                race_totals[row.observation.identity.race_key] += weight

            weights = [
                weight / race_totals[row.observation.identity.race_key]
                for row, weight in zip(
                    rows,
                    weights,
                    strict=True,
                )
            ]

        total = fsum(weights)

        if total <= 0.0:
            raise TyreDegradationError("Training weights must have positive mass.")

        return tuple(weight / total for weight in weights)

    def fit(
        self,
        dataset: AdjustedTyreDataset,
    ) -> TyreLinearFitResult:
        rows, excluded = self.select_observations(dataset)

        race_keys = {row.observation.identity.race_key for row in rows}

        stint_keys = {row.observation.identity.stint_key for row in rows}

        if len(race_keys) < self.config.minimum_training_races:
            raise TyreDegradationError("Insufficient training races.")

        if len(stint_keys) < self.config.minimum_training_stints:
            raise TyreDegradationError("Insufficient training stints.")

        if len(rows) < self.config.minimum_training_observations:
            raise TyreDegradationError("Insufficient training observations.")

        ages = tuple(float(row.observation.age_since_reference) for row in rows)

        targets = tuple(row.adjusted_pace_change_seconds for row in rows)

        base_weights = self.base_weights(rows)

        rate = weighted_linear_rate(
            ages,
            targets,
            base_weights,
            maximum_rate=(self.config.maximum_rate_seconds_per_lap),
        )

        iterations = 1

        converged = self.config.method is TyreLinearFitMethod.LEAST_SQUARES

        if self.config.method is TyreLinearFitMethod.HUBER:
            for iteration in range(
                1,
                self.config.maximum_iterations + 1,
            ):
                robust_weights = tuple(
                    weight
                    * huber_weight(
                        target - rate * age,
                        self.config.huber_delta_seconds,
                    )
                    for age, target, weight in zip(
                        ages,
                        targets,
                        base_weights,
                        strict=True,
                    )
                )

                updated = weighted_linear_rate(
                    ages,
                    targets,
                    robust_weights,
                    maximum_rate=(self.config.maximum_rate_seconds_per_lap),
                )

                iterations = iteration

                difference = abs(updated - rate)

                rate = updated

                if difference <= self.config.convergence_tolerance:
                    converged = True
                    break

        if not converged:
            raise TyreDegradationError("Robust linear fitting did not converge.")

        residuals = tuple(
            rate * age - target
            for age, target in zip(
                ages,
                targets,
                strict=True,
            )
        )

        mae = fsum(
            weight * abs(residual)
            for weight, residual in zip(
                base_weights,
                residuals,
                strict=True,
            )
        )

        rmse = sqrt(
            fsum(
                weight * residual * residual
                for weight, residual in zip(
                    base_weights,
                    residuals,
                    strict=True,
                )
            )
        )

        bias = fsum(
            weight * residual
            for weight, residual in zip(
                base_weights,
                residuals,
                strict=True,
            )
        )

        baseline_rmse = sqrt(
            fsum(
                weight * target * target
                for weight, target in zip(
                    base_weights,
                    targets,
                    strict=True,
                )
            )
        )

        summary = TyreLinearFitSummary(
            source_dataset_fingerprint=(dataset.source_dataset_fingerprint),
            adjusted_dataset_fingerprint=dataset.fingerprint,
            configuration_fingerprint=self.config.fingerprint,
            source_observations=dataset.observation_count,
            training_observations=len(rows),
            training_stints=len(stint_keys),
            training_races=len(race_keys),
            minimum_observed_age_laps=min(row.observation.reference_age_laps for row in rows),
            maximum_observed_age_laps=max(row.observation.tyre_age_laps for row in rows),
            weighted_mae_seconds=mae,
            weighted_rmse_seconds=rmse,
            weighted_bias_seconds=bias,
            zero_baseline_rmse_seconds=baseline_rmse,
            iterations=iterations,
            converged=converged,
            lower_bound_active=rate == 0.0,
            upper_bound_active=(rate == self.config.maximum_rate_seconds_per_lap),
            excluded=excluded,
        )

        return TyreLinearFitResult(
            configuration=self.config,
            curve=TyreDegradationCurve(
                kind=TyreDegradationModelKind.LINEAR,
                linear_rate_seconds_per_lap=rate,
            ),
            summary=summary,
        )
