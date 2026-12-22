"""Chronological evaluation of frozen tyre degradation candidates."""

from dataclasses import dataclass, field

from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearConfig,
    TyreCompoundNonlinearModel,
    TyreCompoundNonlinearResult,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
)
from f1_rsai.modeling.tyre_degradation_math import (
    relative_degradation,
)
from f1_rsai.modeling.tyre_uncertainty_calibration import (
    TyreUncertaintyCalibration,
    TyreUncertaintyCalibrator,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreCalibrationDataset,
    TyreCalibrationObservation,
    TyreUncertaintyConfig,
)
from f1_rsai.modeling.tyre_validation_metrics import (
    TyreCompoundEvaluation,
    TyreEvaluationMetrics,
    compound_evaluation_metrics,
    evaluation_metrics,
)
from f1_rsai.modeling.tyre_validation_split import (
    TYRE_VALIDATION_VERSION,
    TyreChronologicalSplitter,
    TyreValidationPartition,
    TyreValidationSplit,
    TyreValidationSplitConfig,
    dataset_race_keys,
    partition_dataset,
)

CANDIDATE_KINDS = (
    TyreDegradationModelKind.LINEAR,
    TyreDegradationModelKind.QUADRATIC,
    TyreDegradationModelKind.EXPONENTIAL,
    TyreDegradationModelKind.PIECEWISE,
)


@dataclass(frozen=True, slots=True)
class TyreHistoricalEvaluationConfig:
    split_configuration: TyreValidationSplitConfig = field(
        default_factory=TyreValidationSplitConfig
    )

    model_configuration: TyreCompoundNonlinearConfig = field(
        default_factory=TyreCompoundNonlinearConfig
    )

    uncertainty_configuration: TyreUncertaintyConfig = field(default_factory=TyreUncertaintyConfig)

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_VALIDATION_VERSION,
            "split_configuration": (self.split_configuration.payload()),
            "model_configuration": (self.model_configuration.payload()),
            "uncertainty_configuration": (self.uncertainty_configuration.payload()),
            "selection_metric": "race_balanced_rmse_seconds",
            "selection_tie_break": "candidate_inventory_order",
            "evaluation_reference_rows_included": False,
            "evaluation_target_screening": False,
            "refit_after_selection": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def candidate_fingerprint(
    fitted: TyreCompoundNonlinearResult,
    kind: TyreDegradationModelKind,
) -> str:
    return degradation_fingerprint(
        {
            "version": TYRE_VALIDATION_VERSION,
            "fitted_model_fingerprint": fitted.fingerprint(),
            "candidate_kind": kind.value,
        }
    )


@dataclass(frozen=True, slots=True)
class TyreEvaluationPredictionBatch:
    model_kind: TyreDegradationModelKind
    model_fingerprint: str
    dataset_fingerprint: str

    source_observations: int
    reference_observations: int
    outside_training_domain: int

    observations: tuple[TyreCalibrationObservation, ...]

    def __post_init__(self) -> None:
        if (
            self.source_observations
            != self.reference_observations + self.outside_training_domain + len(self.observations)
        ):
            raise TyreDegradationError("Evaluation prediction inventory does not reconcile.")

        if (
            min(
                self.source_observations,
                self.reference_observations,
                self.outside_training_domain,
            )
            < 0
        ):
            raise TyreDegradationError("Negative evaluation observation inventory.")

        keys = tuple(row.row_key for row in self.observations)

        if keys != tuple(sorted(set(keys))):
            raise TyreDegradationError("Evaluation predictions must be unique and ordered.")

        if any(row.model_fingerprint != self.model_fingerprint for row in self.observations):
            raise TyreDegradationError("Evaluation prediction model mismatch.")

    @property
    def eligible_observations(self) -> int:
        return self.source_observations - self.reference_observations

    @property
    def prediction_coverage(self) -> float:
        if self.eligible_observations == 0:
            return 0.0

        return len(self.observations) / self.eligible_observations

    def payload(self) -> dict[str, object]:
        return {
            "model_kind": self.model_kind.value,
            "model_fingerprint": self.model_fingerprint,
            "dataset_fingerprint": self.dataset_fingerprint,
            "source_observations": self.source_observations,
            "reference_observations": self.reference_observations,
            "outside_training_domain": self.outside_training_domain,
            "prediction_observations": len(self.observations),
            "prediction_coverage": self.prediction_coverage,
            "observations": [row.payload() for row in self.observations],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def predict_evaluation_partition(
    fitted: TyreCompoundNonlinearResult,
    dataset: AdjustedTyreDataset,
    kind: TyreDegradationModelKind,
) -> TyreEvaluationPredictionBatch:
    if kind not in CANDIDATE_KINDS:
        raise TyreDegradationError("Unsupported evaluation candidate.")

    digest = candidate_fingerprint(
        fitted,
        kind,
    )

    rows: list[TyreCalibrationObservation] = []

    reference_count = 0
    outside_count = 0

    for adjusted in dataset.observations:
        observation = adjusted.observation

        if observation.race_lap == observation.reference_race_lap:
            reference_count += 1
            continue

        linear_estimate = fitted.linear_result.estimate_for(observation.compound)

        linear_fit = linear_estimate.fit

        if linear_fit is None:
            raise TyreDegradationError("Evaluation compound has no supported linear fit.")

        if kind == TyreDegradationModelKind.LINEAR:
            summary = linear_fit.summary

        else:
            nonlinear_estimate = fitted.estimate_for(observation.compound)

            nonlinear_fit = nonlinear_estimate.fit

            if nonlinear_fit is None:
                raise TyreDegradationError("Evaluation compound has no supported nonlinear fit.")

            summary = nonlinear_fit.linear_summary

        if (
            observation.reference_age_laps < summary.minimum_observed_age_laps
            or observation.tyre_age_laps > summary.maximum_observed_age_laps
        ):
            outside_count += 1
            continue

        curve = fitted.curve_for(
            observation.compound,
            kind,
        )

        prediction = relative_degradation(
            curve,
            observation.tyre_age_laps,
            reference_age_laps=(observation.reference_age_laps),
        )

        identity = observation.identity

        rows.append(
            TyreCalibrationObservation(
                season=identity.season,
                round_number=identity.round_number,
                driver_id=identity.driver_id,
                stint_number=identity.stint_number,
                race_lap=observation.race_lap,
                compound=observation.compound,
                observed_degradation_seconds=(adjusted.adjusted_pace_change_seconds),
                predicted_degradation_seconds=prediction,
                model_fingerprint=digest,
            )
        )

    return TyreEvaluationPredictionBatch(
        model_kind=kind,
        model_fingerprint=digest,
        dataset_fingerprint=dataset.fingerprint,
        source_observations=dataset.observation_count,
        reference_observations=reference_count,
        outside_training_domain=outside_count,
        observations=tuple(rows),
    )


@dataclass(frozen=True, slots=True)
class TyreCandidateEvaluation:
    predictions: TyreEvaluationPredictionBatch
    metrics: TyreEvaluationMetrics

    @property
    def kind(self) -> TyreDegradationModelKind:
        return self.predictions.model_kind

    def payload(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "predictions": self.predictions.payload(),
            "metrics": self.metrics.payload(),
        }


def evaluate_candidate(
    fitted: TyreCompoundNonlinearResult,
    dataset: AdjustedTyreDataset,
    kind: TyreDegradationModelKind,
) -> TyreCandidateEvaluation:
    predictions = predict_evaluation_partition(
        fitted,
        dataset,
        kind,
    )

    return TyreCandidateEvaluation(
        predictions=predictions,
        metrics=evaluation_metrics(predictions.observations),
    )


def select_validation_candidate(
    candidates: tuple[TyreCandidateEvaluation, ...],
) -> TyreCandidateEvaluation:
    if tuple(candidate.kind for candidate in candidates) != CANDIDATE_KINDS:
        raise TyreDegradationError("Validation candidate inventory mismatch.")

    reference_keys = tuple(row.row_key for row in candidates[0].predictions.observations)

    reference_dataset = candidates[0].predictions.dataset_fingerprint

    for candidate in candidates:
        if candidate.predictions.dataset_fingerprint != reference_dataset:
            raise TyreDegradationError("Validation candidates use different datasets.")

        if tuple(row.row_key for row in candidate.predictions.observations) != reference_keys:
            raise TyreDegradationError(
                "Validation candidates require a common prediction inventory."
            )

    return min(
        candidates,
        key=lambda candidate: (
            candidate.metrics.race_balanced_rmse_seconds,
            CANDIDATE_KINDS.index(candidate.kind),
        ),
    )


@dataclass(frozen=True, slots=True)
class TyreCoverageEvaluation:
    observations: int
    covered_observations: int

    races: int
    fully_covered_races: int

    unavailable_observations: int
    fully_evaluable_races: int

    @property
    def observation_coverage(self) -> float | None:
        if self.observations == 0:
            return None

        return self.covered_observations / self.observations

    @property
    def simultaneous_race_coverage(self) -> float | None:
        if self.fully_evaluable_races == 0:
            return None

        return self.fully_covered_races / self.fully_evaluable_races

    def payload(self) -> dict[str, object]:
        return {
            "observations": self.observations,
            "covered_observations": self.covered_observations,
            "races": self.races,
            "fully_covered_races": self.fully_covered_races,
            "unavailable_observations": self.unavailable_observations,
            "fully_evaluable_races": self.fully_evaluable_races,
            "observation_coverage": self.observation_coverage,
            "simultaneous_race_coverage": (self.simultaneous_race_coverage),
            "coverage_scope": "supported_prediction_inventory",
        }


def evaluate_interval_coverage(
    predictions: TyreEvaluationPredictionBatch,
    calibration: TyreUncertaintyCalibration,
) -> TyreCoverageEvaluation:
    if predictions.model_fingerprint != calibration.model_fingerprint:
        raise TyreDegradationError("Test predictions and calibration model mismatch.")

    race_outcomes: dict[
        tuple[int, int],
        list[bool | None],
    ] = {}

    available = 0
    covered = 0
    unavailable = 0

    for row in predictions.observations:
        estimate = calibration.estimate_for(row.compound)

        radius = estimate.radius_seconds

        outcome: bool | None = None

        if radius is None:
            unavailable += 1

        else:
            available += 1

            outcome = row.absolute_residual_seconds <= radius

            covered += int(outcome)

        race_outcomes.setdefault(
            row.race_key,
            [],
        ).append(outcome)

    fully_evaluable = 0
    fully_covered = 0

    for outcomes in race_outcomes.values():
        if any(outcome is None for outcome in outcomes):
            continue

        fully_evaluable += 1

        if all(outcomes):
            fully_covered += 1

    return TyreCoverageEvaluation(
        observations=available,
        covered_observations=covered,
        races=len(race_outcomes),
        fully_covered_races=fully_covered,
        unavailable_observations=unavailable,
        fully_evaluable_races=fully_evaluable,
    )


@dataclass(frozen=True, slots=True)
class TyreHistoricalEvaluationResult:
    configuration: TyreHistoricalEvaluationConfig

    split: TyreValidationSplit

    fitted_model: TyreCompoundNonlinearResult

    training_dataset_fingerprint: str

    validation_candidates: tuple[TyreCandidateEvaluation, ...]

    selected_kind: TyreDegradationModelKind

    calibration_predictions: TyreEvaluationPredictionBatch
    calibration: TyreUncertaintyCalibration

    test_evaluation: TyreCandidateEvaluation
    test_compound_metrics: tuple[TyreCompoundEvaluation, ...]
    test_coverage: TyreCoverageEvaluation

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_VALIDATION_VERSION,
            "configuration": self.configuration.payload(),
            "split": self.split.payload(),
            "training_dataset_fingerprint": (self.training_dataset_fingerprint),
            "fitted_model_fingerprint": (self.fitted_model.fingerprint()),
            "validation_candidates": [
                candidate.payload() for candidate in self.validation_candidates
            ],
            "selected_kind": self.selected_kind.value,
            "calibration_predictions": (self.calibration_predictions.payload()),
            "calibration": self.calibration.payload(),
            "test_evaluation": self.test_evaluation.payload(),
            "test_compound_metrics": [result.payload() for result in self.test_compound_metrics],
            "test_coverage": self.test_coverage.payload(),
            "selection_partition": "validation",
            "evaluation_partition": "test",
            "historical_acceptance_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreHistoricalEvaluator:
    """Fit, select, calibrate and evaluate in chronological order."""

    def __init__(
        self,
        configuration: TyreHistoricalEvaluationConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreHistoricalEvaluationConfig()

    def evaluate(
        self,
        dataset: AdjustedTyreDataset,
    ) -> TyreHistoricalEvaluationResult:
        config = self.configuration

        split = TyreChronologicalSplitter(config.split_configuration).split(dataset)

        training = partition_dataset(
            dataset,
            split,
            TyreValidationPartition.TRAIN,
        )

        validation = partition_dataset(
            dataset,
            split,
            TyreValidationPartition.VALIDATION,
        )

        fitted = TyreCompoundNonlinearModel(config.model_configuration).fit(training)

        validation_candidates = tuple(
            evaluate_candidate(
                fitted,
                validation,
                kind,
            )
            for kind in CANDIDATE_KINDS
        )

        selected = select_validation_candidate(validation_candidates)

        calibration_dataset = partition_dataset(
            dataset,
            split,
            TyreValidationPartition.CALIBRATION,
        )

        calibration_predictions = predict_evaluation_partition(
            fitted,
            calibration_dataset,
            selected.kind,
        )

        calibration_input = TyreCalibrationDataset(
            model_fingerprint=(calibration_predictions.model_fingerprint),
            source_dataset_fingerprint=(calibration_dataset.fingerprint),
            training_races=(dataset_race_keys(training) + dataset_race_keys(validation)),
            observations=(calibration_predictions.observations),
        )

        calibration = TyreUncertaintyCalibrator(config.uncertainty_configuration).fit(
            calibration_input
        )

        test = partition_dataset(
            dataset,
            split,
            TyreValidationPartition.TEST,
        )

        test_evaluation = evaluate_candidate(
            fitted,
            test,
            selected.kind,
        )

        return TyreHistoricalEvaluationResult(
            configuration=config,
            split=split,
            fitted_model=fitted,
            training_dataset_fingerprint=training.fingerprint,
            validation_candidates=validation_candidates,
            selected_kind=selected.kind,
            calibration_predictions=calibration_predictions,
            calibration=calibration,
            test_evaluation=test_evaluation,
            test_compound_metrics=compound_evaluation_metrics(
                test_evaluation.predictions.observations
            ),
            test_coverage=evaluate_interval_coverage(
                test_evaluation.predictions,
                calibration,
            ),
        )
