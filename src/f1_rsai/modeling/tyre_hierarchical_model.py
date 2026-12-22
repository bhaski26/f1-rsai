"""Regularized driver and circuit tyre degradation effects."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import fsum, sqrt

import numpy as np
from scipy.optimize import lsq_linear

from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearModel,
    TyreCompoundNonlinearResult,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
    AdjustedTyreObservation,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_degradation_math import (
    marginal_degradation_rate,
    relative_degradation,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TYRE_HIERARCHICAL_VERSION,
    TyreCircuitInventory,
    TyreHierarchicalConfig,
    TyreHierarchicalFitSummary,
    TyreHierarchyEffect,
    TyreHierarchyLevel,
    TyreHierarchyStatus,
)
from f1_rsai.modeling.tyre_linear_model import (
    TyreLinearModel,
)

EffectKey = tuple[str, str, str]


def regularized_rate_adjustment(
    elapsed_ages: tuple[float, ...],
    residuals: tuple[float, ...],
    weights: tuple[float, ...],
    *,
    regularization: float,
    lower_bound: float,
    upper_bound: float,
) -> float:
    """Solve one bounded regularized least-squares coordinate."""

    if not (len(elapsed_ages) == len(residuals) == len(weights)) or not elapsed_ages:
        raise TyreDegradationError("Invalid adjustment training arrays.")

    validate_finite_number(
        "regularization",
        regularization,
    )

    validate_finite_number(
        "lower_bound",
        lower_bound,
    )

    validate_finite_number(
        "upper_bound",
        upper_bound,
    )

    if regularization <= 0:
        raise TyreDegradationError("Regularization must be positive.")

    if lower_bound > upper_bound:
        raise TyreDegradationError("Invalid adjustment bounds.")

    for age, residual, weight in zip(
        elapsed_ages,
        residuals,
        weights,
        strict=True,
    ):
        validate_finite_number(
            "elapsed_age",
            age,
            minimum=0.0,
        )

        validate_finite_number(
            "residual",
            residual,
        )

        validate_finite_number(
            "weight",
            weight,
            minimum=0.0,
        )

    if fsum(weights) <= 0:
        raise TyreDegradationError("Adjustment weights must have positive mass.")

    numerator = fsum(
        weight * age * residual
        for age, residual, weight in zip(
            elapsed_ages,
            residuals,
            weights,
            strict=True,
        )
    )

    denominator = regularization + fsum(
        weight * age * age
        for age, weight in zip(
            elapsed_ages,
            weights,
            strict=True,
        )
    )

    estimate = numerator / denominator

    validate_finite_number(
        "adjustment",
        estimate,
    )

    return max(
        lower_bound,
        min(upper_bound, estimate),
    )


@dataclass(frozen=True, slots=True)
class TyreHierarchicalPrediction:
    compound: TyreDegradationCompound
    driver_id: str
    circuit_id: str

    tyre_age_laps: float
    reference_age_laps: float

    baseline_degradation_seconds: float

    circuit_effect: TyreHierarchyEffect
    driver_effect: TyreHierarchyEffect

    degradation_seconds: float
    marginal_rate_seconds_per_lap: float

    extrapolated: bool

    model_fingerprint: str

    def __post_init__(self) -> None:
        validate_digest(
            "model_fingerprint",
            self.model_fingerprint,
        )

        for name in (
            "tyre_age_laps",
            "reference_age_laps",
            "baseline_degradation_seconds",
            "degradation_seconds",
            "marginal_rate_seconds_per_lap",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if self.tyre_age_laps < self.reference_age_laps:
            raise TyreDegradationError("Prediction age precedes reference age.")

        if type(self.extrapolated) is not bool:
            raise TyreDegradationError("Invalid extrapolation flag.")

        if (
            self.circuit_effect.level != TyreHierarchyLevel.CIRCUIT
            or self.driver_effect.level != TyreHierarchyLevel.DRIVER
        ):
            raise TyreDegradationError("Prediction hierarchy level mismatch.")

        if (
            self.circuit_effect.compound != self.compound
            or self.driver_effect.compound != self.compound
            or self.circuit_effect.group_id != self.circuit_id
            or self.driver_effect.group_id != self.driver_id
        ):
            raise TyreDegradationError("Prediction hierarchy identity mismatch.")

        expected = self.baseline_degradation_seconds + (
            self.tyre_age_laps - self.reference_age_laps
        ) * (
            self.circuit_effect.adjustment_seconds_per_lap
            + self.driver_effect.adjustment_seconds_per_lap
        )

        if abs(expected - self.degradation_seconds) > 1e-8:
            raise TyreDegradationError("Prediction degradation components do not reconcile.")

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "driver_id": self.driver_id,
            "circuit_id": self.circuit_id,
            "tyre_age_laps": self.tyre_age_laps,
            "reference_age_laps": self.reference_age_laps,
            "baseline_degradation_seconds": (self.baseline_degradation_seconds),
            "circuit_effect": self.circuit_effect.payload(),
            "driver_effect": self.driver_effect.payload(),
            "degradation_seconds": self.degradation_seconds,
            "marginal_rate_seconds_per_lap": (self.marginal_rate_seconds_per_lap),
            "extrapolated": self.extrapolated,
            "model_fingerprint": self.model_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class TyreHierarchicalFitResult:
    configuration: TyreHierarchicalConfig
    adjusted_dataset_fingerprint: str
    circuit_inventory: TyreCircuitInventory
    baseline: TyreCompoundNonlinearResult
    effects: tuple[TyreHierarchyEffect, ...]
    summary: TyreHierarchicalFitSummary

    def __post_init__(self) -> None:
        validate_digest(
            "adjusted_dataset_fingerprint",
            self.adjusted_dataset_fingerprint,
        )

        if (
            self.baseline.linear_result.adjusted_dataset_fingerprint
            != self.adjusted_dataset_fingerprint
        ):
            raise TyreDegradationError("Hierarchical baseline provenance mismatch.")

        if self.baseline.configuration != self.configuration.baseline_configuration:
            raise TyreDegradationError("Hierarchical baseline configuration mismatch.")

        if (
            self.circuit_inventory.source_dataset_fingerprint
            != self.baseline.linear_result.pooled_fit.summary.source_dataset_fingerprint
        ):
            raise TyreDegradationError("Hierarchical circuit provenance mismatch.")

        keys = tuple(effect.key for effect in self.effects)

        if keys != tuple(sorted(set(keys))):
            raise TyreDegradationError("Hierarchy effects must be unique and ordered.")

        for effect in self.effects:
            if (
                abs(effect.adjustment_seconds_per_lap)
                > self.configuration.maximum_absolute_adjustment
            ):
                raise TyreDegradationError("Hierarchy adjustment exceeds configured bounds.")

            if effect.status == TyreHierarchyStatus.UNKNOWN_GROUP:
                raise TyreDegradationError("Unknown groups cannot be stored as fitted effects.")

        pooled = self.baseline.linear_result.pooled_fit.summary

        if (
            self.summary.training_observations != pooled.training_observations
            or self.summary.training_stints != pooled.training_stints
            or self.summary.training_races != pooled.training_races
        ):
            raise TyreDegradationError("Hierarchical training inventory mismatch.")

    def effect_for(
        self,
        level: TyreHierarchyLevel,
        compound: TyreDegradationCompound,
        group_id: str,
    ) -> TyreHierarchyEffect:
        key = (
            level.value,
            compound.value,
            group_id,
        )

        for effect in self.effects:
            if effect.key == key:
                return effect

        return TyreHierarchyEffect(
            level=level,
            compound=compound,
            group_id=group_id,
            status=TyreHierarchyStatus.UNKNOWN_GROUP,
            training_races=0,
            training_stints=0,
            training_observations=0,
            adjustment_seconds_per_lap=0.0,
        )

    def predict(
        self,
        compound: TyreDegradationCompound,
        *,
        driver_id: str,
        circuit_id: str,
        tyre_age_laps: float,
        reference_age_laps: float,
    ) -> TyreHierarchicalPrediction:
        config = self.configuration

        validate_finite_number(
            "tyre_age_laps",
            tyre_age_laps,
            minimum=0.0,
            maximum=config.maximum_prediction_age_laps,
        )

        validate_finite_number(
            "reference_age_laps",
            reference_age_laps,
            minimum=0.0,
            maximum=tyre_age_laps,
        )

        curve = self.baseline.curve_for(
            compound,
            config.model_kind,
        )

        linear = self.baseline.linear_result.estimate_for(compound)

        if config.model_kind.value == "linear":
            if linear.fit is None:
                raise TyreDegradationError("Linear baseline unavailable.")

            evidence = linear.fit.summary

        else:
            nonlinear = self.baseline.estimate_for(compound)

            if nonlinear.fit is None:
                raise TyreDegradationError("Nonlinear baseline unavailable.")

            evidence = nonlinear.fit.linear_summary

        extrapolated = (
            reference_age_laps < evidence.minimum_observed_age_laps
            or tyre_age_laps > evidence.maximum_observed_age_laps
        )

        if extrapolated and not config.allow_extrapolation:
            raise TyreDegradationError("Hierarchical prediction would extrapolate.")

        circuit = self.effect_for(
            TyreHierarchyLevel.CIRCUIT,
            compound,
            circuit_id,
        )

        driver = self.effect_for(
            TyreHierarchyLevel.DRIVER,
            compound,
            driver_id,
        )

        baseline_seconds = relative_degradation(
            curve,
            tyre_age_laps,
            reference_age_laps=reference_age_laps,
        )

        adjustment = circuit.adjustment_seconds_per_lap + driver.adjustment_seconds_per_lap

        degradation = baseline_seconds + adjustment * (tyre_age_laps - reference_age_laps)

        marginal = (
            marginal_degradation_rate(
                curve,
                tyre_age_laps,
            )
            + adjustment
        )

        validate_finite_number(
            "degradation",
            degradation,
            minimum=0.0,
            maximum=config.maximum_degradation_seconds,
        )

        validate_finite_number(
            "marginal_rate",
            marginal,
            minimum=0.0,
        )

        return TyreHierarchicalPrediction(
            compound=compound,
            driver_id=driver_id,
            circuit_id=circuit_id,
            tyre_age_laps=tyre_age_laps,
            reference_age_laps=reference_age_laps,
            baseline_degradation_seconds=baseline_seconds,
            circuit_effect=circuit,
            driver_effect=driver,
            degradation_seconds=degradation,
            marginal_rate_seconds_per_lap=marginal,
            extrapolated=extrapolated,
            model_fingerprint=self.fingerprint(),
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_HIERARCHICAL_VERSION,
            "configuration": self.configuration.payload(),
            "adjusted_dataset_fingerprint": (self.adjusted_dataset_fingerprint),
            "circuit_inventory": self.circuit_inventory.payload(),
            "baseline": self.baseline.payload(),
            "effects": [effect.payload() for effect in self.effects],
            "summary": self.summary.payload(),
            "historically_validated": False,
            "causal_driver_effects_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class _HierarchyTrainingRow:
    observation: AdjustedTyreObservation
    circuit_id: str
    elapsed_age: float
    residual: float
    weight: float

    @property
    def circuit_key(self) -> EffectKey:
        return (
            TyreHierarchyLevel.CIRCUIT.value,
            self.observation.observation.compound.value,
            self.circuit_id,
        )

    @property
    def driver_key(self) -> EffectKey:
        return (
            TyreHierarchyLevel.DRIVER.value,
            self.observation.observation.compound.value,
            self.observation.observation.identity.driver_id,
        )


class TyreHierarchicalModel:
    """Estimate regularized compound-conditioned hierarchy effects."""

    def __init__(
        self,
        configuration: TyreHierarchicalConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreHierarchicalConfig()

    def _group_effect(
        self,
        key: EffectKey,
        rows: tuple[_HierarchyTrainingRow, ...],
    ) -> TyreHierarchyEffect:
        config = self.configuration

        level = TyreHierarchyLevel(key[0])
        compound = TyreDegradationCompound(key[1])

        races = len({row.observation.observation.identity.race_key for row in rows})

        stints = len({row.observation.observation.identity.stint_key for row in rows})

        observations = len(rows)

        if level == TyreHierarchyLevel.CIRCUIT:
            eligible = (
                races >= config.minimum_circuit_races
                and stints >= config.minimum_circuit_stints
                and observations >= config.minimum_circuit_observations
            )

        else:
            eligible = (
                races >= config.minimum_driver_races
                and stints >= config.minimum_driver_stints
                and observations >= config.minimum_driver_observations
            )

        status = (
            TyreHierarchyStatus.ESTIMATED if eligible else TyreHierarchyStatus.INSUFFICIENT_EVIDENCE
        )

        return TyreHierarchyEffect(
            level=level,
            compound=compound,
            group_id=key[2],
            status=status,
            training_races=races,
            training_stints=stints,
            training_observations=observations,
            adjustment_seconds_per_lap=0.0,
        )

    def _regularization(
        self,
        key: EffectKey,
    ) -> float:
        if key[0] == TyreHierarchyLevel.CIRCUIT.value:
            return self.configuration.circuit_regularization

        return self.configuration.driver_regularization

    def fit(
        self,
        dataset: AdjustedTyreDataset,
        circuit_inventory: TyreCircuitInventory,
    ) -> TyreHierarchicalFitResult:
        config = self.configuration

        if circuit_inventory.source_dataset_fingerprint != dataset.source_dataset_fingerprint:
            raise TyreDegradationError("Circuit inventory source provenance mismatch.")

        for row in dataset.observations:
            circuit_inventory.circuit_for(row.observation.identity.race_key)

        baseline = TyreCompoundNonlinearModel(config.baseline_configuration).fit(dataset)

        selection = config.baseline_configuration.nonlinear_configuration.selection

        linear_model = TyreLinearModel(selection)

        retained, _ = linear_model.select_observations(dataset)

        weights = linear_model.base_weights(retained)

        rows: list[_HierarchyTrainingRow] = []

        for row, weight in zip(
            retained,
            weights,
            strict=True,
        ):
            observation = row.observation

            curve = baseline.curve_for(
                observation.compound,
                config.model_kind,
            )

            prediction = relative_degradation(
                curve,
                observation.tyre_age_laps,
                reference_age_laps=observation.reference_age_laps,
            )

            rows.append(
                _HierarchyTrainingRow(
                    observation=row,
                    circuit_id=circuit_inventory.circuit_for(observation.identity.race_key),
                    elapsed_age=float(observation.age_since_reference),
                    residual=(row.adjusted_pace_change_seconds - prediction),
                    weight=float(weight),
                )
            )

        grouped: dict[
            EffectKey,
            list[_HierarchyTrainingRow],
        ] = defaultdict(list)

        for training_row in rows:
            grouped[training_row.circuit_key].append(training_row)

            grouped[training_row.driver_key].append(training_row)

        effects = {
            key: self._group_effect(
                key,
                tuple(grouped[key]),
            )
            for key in sorted(grouped)
        }

        coefficients = {key: 0.0 for key in effects}

        # Allocate at most half of the baseline's minimum
        # marginal degradation rate to each negative effect.
        # This guarantees monotonicity even for unseen
        # driver-circuit combinations.
        lower_bounds = {
            key: -min(
                config.maximum_absolute_adjustment,
                marginal_degradation_rate(
                    baseline.curve_for(
                        effect.compound,
                        config.model_kind,
                    ),
                    0.0,
                )
                / 2.0,
            )
            for key, effect in effects.items()
        }

        # Solve all supported hierarchy effects jointly.
        # Ridge penalties are represented by augmented rows.
        active_keys = tuple(
            key for key in sorted(effects) if effects[key].status == TyreHierarchyStatus.ESTIMATED
        )

        iterations = 1
        converged = True

        if active_keys:
            column_by_key = {key: index for index, key in enumerate(active_keys)}

            observation_count = len(rows)
            parameter_count = len(active_keys)

            design = np.zeros(
                (
                    observation_count + parameter_count,
                    parameter_count,
                ),
                dtype=np.float64,
            )

            targets = np.zeros(
                observation_count + parameter_count,
                dtype=np.float64,
            )

            for row_index, training_row in enumerate(rows):
                root_weight = sqrt(training_row.weight)

                targets[row_index] = root_weight * training_row.residual

                for key in (
                    training_row.circuit_key,
                    training_row.driver_key,
                ):
                    column = column_by_key.get(key)

                    if column is not None:
                        design[row_index, column] = root_weight * training_row.elapsed_age

            for column, key in enumerate(active_keys):
                design[
                    observation_count + column,
                    column,
                ] = sqrt(self._regularization(key))

            lower = np.asarray(
                [lower_bounds[key] for key in active_keys],
                dtype=np.float64,
            )

            upper = np.full(
                parameter_count,
                config.maximum_absolute_adjustment,
                dtype=np.float64,
            )

            if (
                not np.all(np.isfinite(design))
                or not np.all(np.isfinite(targets))
                or not np.all(np.isfinite(lower))
                or not np.all(np.isfinite(upper))
            ):
                raise TyreDegradationError("Nonfinite hierarchical optimization inputs.")

            solution = lsq_linear(
                design,
                targets,
                bounds=(lower, upper),
                method="bvls",
                tol=config.convergence_tolerance,
                max_iter=config.maximum_iterations,
            )

            iterations = max(1, int(solution.nit))
            converged = bool(solution.success)

            if not converged:
                raise TyreDegradationError("Hierarchical fitting failed to converge.")

            values = np.asarray(
                solution.x,
                dtype=np.float64,
            )

            if values.shape != (parameter_count,):
                raise TyreDegradationError("Invalid hierarchical solution dimensions.")

            if not np.all(np.isfinite(values)):
                raise TyreDegradationError("Nonfinite hierarchical solution.")

            bound_tolerance = max(
                config.convergence_tolerance,
                1e-12,
            )

            if np.any(values < lower - bound_tolerance) or np.any(values > upper + bound_tolerance):
                raise TyreDegradationError("Hierarchical solution violates bounds.")

            values = np.clip(
                values,
                lower,
                upper,
            )

            for key, value in zip(
                active_keys,
                values,
                strict=True,
            ):
                coefficients[key] = float(value)

        baseline_mse = fsum(row.weight * row.residual**2 for row in rows)

        hierarchical_mse = fsum(
            row.weight
            * (
                row.residual
                - row.elapsed_age * (coefficients[row.circuit_key] + coefficients[row.driver_key])
            )
            ** 2
            for row in rows
        )

        penalty = fsum(
            self._regularization(key) * coefficient**2 for key, coefficient in coefficients.items()
        )

        summary = TyreHierarchicalFitSummary(
            training_observations=len(rows),
            training_stints=len({row.observation.observation.identity.stint_key for row in rows}),
            training_races=len({row.observation.observation.identity.race_key for row in rows}),
            baseline_weighted_rmse_seconds=sqrt(baseline_mse),
            hierarchical_weighted_rmse_seconds=sqrt(hierarchical_mse),
            baseline_objective=baseline_mse,
            hierarchical_objective=(hierarchical_mse + penalty),
            iterations=iterations,
            converged=converged,
        )

        fitted_effects = tuple(
            replace(
                effects[key],
                adjustment_seconds_per_lap=coefficients[key],
            )
            for key in sorted(effects)
        )

        return TyreHierarchicalFitResult(
            configuration=config,
            adjusted_dataset_fingerprint=dataset.fingerprint,
            circuit_inventory=circuit_inventory,
            baseline=baseline,
            effects=fitted_effects,
            summary=summary,
        )
