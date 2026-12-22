from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitMethod,
)
from f1_rsai.modeling.tyre_linear_model import (
    TyreLinearModel,
)
from f1_rsai.modeling.tyre_nonlinear_contract import (
    TyreNonlinearCandidate,
    TyreNonlinearFitConfig,
    TyreNonlinearFitResult,
)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _TrainingArrays:
    ages: FloatArray
    reference_ages: FloatArray
    targets: FloatArray
    weights: FloatArray

    @property
    def elapsed(self) -> FloatArray:
        return self.ages - self.reference_ages


@dataclass(frozen=True, slots=True)
class _SearchResult:
    parameters: tuple[float, ...]
    objective: float
    evaluations: int


def weighted_objective(
    residuals: FloatArray,
    weights: FloatArray,
    *,
    method: TyreLinearFitMethod,
    delta: float,
) -> float:
    if (
        residuals.ndim != 1
        or weights.ndim != 1
        or residuals.shape != weights.shape
        or residuals.size == 0
    ):
        raise TyreDegradationError("Invalid objective array dimensions.")

    if (
        not np.all(np.isfinite(residuals))
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0.0)
        or float(np.sum(weights)) <= 0.0
    ):
        raise TyreDegradationError("Invalid objective values or weights.")

    if not isfinite(delta) or delta <= 0.0:
        raise TyreDegradationError("Invalid Huber delta.")

    if method is TyreLinearFitMethod.LEAST_SQUARES:
        losses = 0.5 * residuals**2

    elif method is TyreLinearFitMethod.HUBER:
        magnitude = np.abs(residuals)

        losses = np.where(
            magnitude <= delta,
            0.5 * residuals**2,
            delta * (magnitude - 0.5 * delta),
        )

    else:
        raise TyreDegradationError("Unsupported fitting objective.")

    result = float(np.dot(weights, losses))

    if not isfinite(result):
        raise TyreDegradationError("Nonfinite fitting objective.")

    return result


class TyreNonlinearModel:
    def __init__(
        self,
        config: TyreNonlinearFitConfig | None = None,
    ) -> None:
        self.config = config or TyreNonlinearFitConfig()

    def _training_arrays(
        self,
        dataset: AdjustedTyreDataset,
        excluded_keys: set[tuple[int, int, str, int, int]],
    ) -> _TrainingArrays:
        rows = tuple(row for row in dataset.observations if row.row_key not in excluded_keys)

        if not rows:
            raise TyreDegradationError("No retained nonlinear training observations.")

        ages = np.asarray(
            [row.observation.tyre_age_laps for row in rows],
            dtype=np.float64,
        )

        references = np.asarray(
            [row.observation.reference_age_laps for row in rows],
            dtype=np.float64,
        )

        targets = np.asarray(
            [row.adjusted_pace_change_seconds for row in rows],
            dtype=np.float64,
        )

        weights = np.asarray(
            TyreLinearModel(self.config.selection).base_weights(rows),
            dtype=np.float64,
        )

        if np.any(ages <= references):
            raise TyreDegradationError("Nonlinear fitting requires positive age differences.")

        if np.any(ages > self.config.maximum_supported_age_laps):
            raise TyreDegradationError("Training tyre age exceeds supported domain.")

        for array in (
            ages,
            references,
            targets,
            weights,
        ):
            if not np.all(np.isfinite(array)):
                raise TyreDegradationError("Nonfinite nonlinear training values.")

            array.setflags(write=False)

        return _TrainingArrays(
            ages=ages,
            reference_ages=references,
            targets=targets,
            weights=weights,
        )

    def _objective(
        self,
        residuals: FloatArray,
        data: _TrainingArrays,
    ) -> float:
        return weighted_objective(
            residuals,
            data.weights,
            method=self.config.selection.method,
            delta=self.config.selection.huber_delta_seconds,
        )

    def _solver_residuals(
        self,
        residuals: FloatArray,
        data: _TrainingArrays,
    ) -> FloatArray:
        if self.config.selection.method is TyreLinearFitMethod.LEAST_SQUARES:
            return np.sqrt(data.weights) * residuals

        delta = self.config.selection.huber_delta_seconds

        magnitude = np.abs(residuals)

        transformed = np.where(
            magnitude <= delta,
            magnitude,
            np.sqrt(
                np.maximum(
                    0.0,
                    2.0 * delta * magnitude - delta**2,
                )
            ),
        )

        return np.sqrt(data.weights) * np.sign(residuals) * transformed

    def _solve_design(
        self,
        design: FloatArray,
        data: _TrainingArrays,
        upper_bounds: tuple[float, ...],
        initial: tuple[float, ...],
    ) -> _SearchResult | None:
        upper = np.asarray(
            upper_bounds,
            dtype=np.float64,
        )

        lower = np.zeros_like(upper)

        start = np.clip(
            np.asarray(
                initial,
                dtype=np.float64,
            ),
            lower,
            upper,
        )

        def residual_function(
            parameters: FloatArray,
        ) -> FloatArray:
            prediction = design @ parameters

            return self._solver_residuals(
                prediction - data.targets,
                data,
            )

        optimized: Any = least_squares(
            residual_function,
            x0=start,
            bounds=(lower, upper),
            method="trf",
            loss="linear",
            ftol=self.config.optimization_tolerance,
            xtol=self.config.optimization_tolerance,
            gtol=self.config.optimization_tolerance,
            max_nfev=(self.config.maximum_function_evaluations),
        )

        if not bool(optimized.success):
            return None

        parameters = np.asarray(
            optimized.x,
            dtype=np.float64,
        )

        if (
            not np.all(np.isfinite(parameters))
            or np.any(parameters < lower)
            or np.any(parameters > upper)
        ):
            return None

        residuals = design @ parameters - data.targets

        return _SearchResult(
            parameters=tuple(float(value) for value in parameters),
            objective=self._objective(
                residuals,
                data,
            ),
            evaluations=int(optimized.nfev),
        )

    def _candidate(
        self,
        curve: TyreDegradationCurve,
        predictions: FloatArray,
        data: _TrainingArrays,
        *,
        evaluations: int,
        successes: int,
        attempts: int,
    ) -> TyreNonlinearCandidate:
        residuals = predictions - data.targets

        if not np.all(np.isfinite(residuals)):
            raise TyreDegradationError("Nonfinite nonlinear predictions.")

        return TyreNonlinearCandidate(
            curve=curve,
            weighted_mae_seconds=float(
                np.dot(
                    data.weights,
                    np.abs(residuals),
                )
            ),
            weighted_rmse_seconds=float(
                np.sqrt(
                    np.dot(
                        data.weights,
                        residuals**2,
                    )
                )
            ),
            weighted_bias_seconds=float(
                np.dot(
                    data.weights,
                    residuals,
                )
            ),
            weighted_objective=self._objective(
                residuals,
                data,
            ),
            function_evaluations=evaluations,
            successful_searches=successes,
            attempted_searches=attempts,
        )

    def _fit_quadratic(
        self,
        data: _TrainingArrays,
        linear_rate: float,
    ) -> TyreNonlinearCandidate:
        design = np.column_stack(
            (
                data.elapsed,
                data.elapsed * (data.ages + data.reference_ages),
            )
        )

        fitted = self._solve_design(
            design,
            data,
            (
                self.config.selection.maximum_rate_seconds_per_lap,
                self.config.maximum_quadratic_rate,
            ),
            (linear_rate, 0.001),
        )

        if fitted is None:
            raise TyreDegradationError("Quadratic optimization did not converge.")

        beta, gamma = fitted.parameters

        curve = TyreDegradationCurve(
            kind=TyreDegradationModelKind.QUADRATIC,
            linear_rate_seconds_per_lap=beta,
            quadratic_rate_seconds_per_lap_squared=gamma,
        )

        predictions = design @ np.asarray(
            fitted.parameters,
            dtype=np.float64,
        )

        return self._candidate(
            curve,
            predictions,
            data,
            evaluations=fitted.evaluations,
            successes=1,
            attempts=1,
        )

    def _exponential_design(
        self,
        data: _TrainingArrays,
        growth: float,
    ) -> FloatArray:
        values = np.exp(growth * data.reference_ages) * np.expm1(growth * data.elapsed)

        return values.reshape(-1, 1)

    def _fit_exponential(
        self,
        data: _TrainingArrays,
        linear_rate: float,
    ) -> TyreNonlinearCandidate:
        growth_grid = np.geomspace(
            self.config.minimum_exponential_growth,
            self.config.maximum_exponential_growth,
            self.config.exponential_grid_size,
        )

        successful: list[tuple[float, _SearchResult]] = []

        attempts = 0
        evaluations = 0

        for value in growth_grid:
            growth = float(value)

            design = self._exponential_design(
                data,
                growth,
            )

            fitted = self._solve_design(
                design,
                data,
                (self.config.maximum_exponential_scale,),
                (
                    min(
                        self.config.maximum_exponential_scale,
                        linear_rate / growth,
                    ),
                ),
            )

            attempts += 1

            if fitted is not None:
                successful.append((growth, fitted))

                evaluations += fitted.evaluations

        if not successful:
            raise TyreDegradationError("Exponential grid search did not converge.")

        growth, best = min(
            successful,
            key=lambda item: (
                item[1].objective,
                item[0],
            ),
        )

        def residual_function(
            parameters: FloatArray,
        ) -> FloatArray:
            scale = float(parameters[0])
            candidate_growth = float(parameters[1])

            design = self._exponential_design(
                data,
                candidate_growth,
            )

            predictions = scale * design[:, 0]

            return self._solver_residuals(
                predictions - data.targets,
                data,
            )

        refined: Any = least_squares(
            residual_function,
            x0=np.asarray(
                (
                    best.parameters[0],
                    growth,
                ),
                dtype=np.float64,
            ),
            bounds=(
                (
                    0.0,
                    self.config.minimum_exponential_growth,
                ),
                (
                    self.config.maximum_exponential_scale,
                    self.config.maximum_exponential_growth,
                ),
            ),
            method="trf",
            loss="linear",
            ftol=self.config.optimization_tolerance,
            xtol=self.config.optimization_tolerance,
            gtol=self.config.optimization_tolerance,
            max_nfev=(self.config.maximum_function_evaluations),
        )

        attempts += 1
        successes = len(successful)

        scale = best.parameters[0]

        if bool(refined.success):
            refined_scale = float(refined.x[0])
            refined_growth = float(refined.x[1])

            if (
                isfinite(refined_scale)
                and isfinite(refined_growth)
                and 0.0 <= refined_scale <= self.config.maximum_exponential_scale
                and self.config.minimum_exponential_growth
                <= refined_growth
                <= self.config.maximum_exponential_growth
            ):
                successes += 1
                evaluations += int(refined.nfev)

                refined_predictions = (
                    refined_scale
                    * self._exponential_design(
                        data,
                        refined_growth,
                    )[:, 0]
                )

                refined_objective = self._objective(
                    refined_predictions - data.targets,
                    data,
                )

                if refined_objective <= best.objective:
                    scale = refined_scale
                    growth = refined_growth

        curve = TyreDegradationCurve(
            kind=TyreDegradationModelKind.EXPONENTIAL,
            exponential_scale_seconds=scale,
            exponential_growth_per_lap=growth,
        )

        predictions = (
            scale
            * self._exponential_design(
                data,
                growth,
            )[:, 0]
        )

        return self._candidate(
            curve,
            predictions,
            data,
            evaluations=evaluations,
            successes=successes,
            attempts=attempts,
        )

    def _fit_piecewise(
        self,
        data: _TrainingArrays,
        linear_rate: float,
    ) -> TyreNonlinearCandidate:
        successful: list[tuple[int, _SearchResult]] = []

        attempts = 0
        evaluations = 0

        for cliff in range(
            self.config.minimum_cliff_age_laps,
            self.config.maximum_cliff_age_laps + 1,
        ):
            before = int(np.count_nonzero(data.ages <= cliff))

            after = int(np.count_nonzero(data.ages > cliff))

            minimum = self.config.minimum_cliff_side_observations

            if before < minimum or after < minimum:
                continue

            hinge = np.maximum(
                0.0,
                data.ages - cliff,
            ) - np.maximum(
                0.0,
                data.reference_ages - cliff,
            )

            design = np.column_stack(
                (
                    data.elapsed,
                    hinge,
                )
            )

            if np.linalg.matrix_rank(design) < 2:
                continue

            fitted = self._solve_design(
                design,
                data,
                (
                    self.config.selection.maximum_rate_seconds_per_lap,
                    self.config.maximum_cliff_rate,
                ),
                (
                    linear_rate,
                    0.01,
                ),
            )

            attempts += 1

            if fitted is not None:
                successful.append((cliff, fitted))

                evaluations += fitted.evaluations

        if not successful:
            raise TyreDegradationError("No supported piecewise breakpoint converged.")

        cliff, best = min(
            successful,
            key=lambda item: (
                item[1].objective,
                item[0],
            ),
        )

        beta, gamma = best.parameters

        curve = TyreDegradationCurve(
            kind=TyreDegradationModelKind.PIECEWISE,
            linear_rate_seconds_per_lap=beta,
            cliff_age_laps=float(cliff),
            cliff_rate_seconds_per_lap=gamma,
        )

        predictions = beta * data.elapsed + gamma * (
            np.maximum(
                0.0,
                data.ages - cliff,
            )
            - np.maximum(
                0.0,
                data.reference_ages - cliff,
            )
        )

        return self._candidate(
            curve,
            predictions,
            data,
            evaluations=evaluations,
            successes=len(successful),
            attempts=attempts,
        )

    def fit(
        self,
        dataset: AdjustedTyreDataset,
    ) -> TyreNonlinearFitResult:
        linear = TyreLinearModel(self.config.selection).fit(dataset)

        excluded_keys = {row.row_key for row in linear.summary.excluded}

        data = self._training_arrays(
            dataset,
            excluded_keys,
        )

        if data.targets.size != linear.summary.training_observations:
            raise TyreDegradationError("Nonlinear training inventory differs from baseline.")

        rate = linear.rate_seconds_per_lap

        candidates = (
            self._fit_quadratic(data, rate),
            self._fit_exponential(data, rate),
            self._fit_piecewise(data, rate),
        )

        return TyreNonlinearFitResult(
            configuration=self.config,
            adjusted_dataset_fingerprint=(dataset.fingerprint),
            linear_model_fingerprint=linear.fingerprint,
            linear_summary=linear.summary,
            candidates=candidates,
        )
