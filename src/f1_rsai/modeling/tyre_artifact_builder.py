"""Build inference artifacts from frozen tyre model fits."""

from f1_rsai.modeling.tyre_artifact_contract import (
    TyreArtifactCurve,
    TyreArtifactCurveStatus,
    TyreArtifactError,
    TyreArtifactEvidence,
    TyreModelArtifact,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_historical_evaluation import (
    TyreHistoricalEvaluationResult,
)


class TyreArtifactBuilder:
    """Convert fitted compound curves into portable artifacts."""

    def build(
        self,
        fitted: TyreCompoundNonlinearResult,
        kind: TyreDegradationModelKind,
        *,
        maximum_prediction_age_laps: float = 80.0,
        maximum_degradation_seconds: float = 30.0,
    ) -> TyreModelArtifact:
        return self._build(
            fitted,
            kind,
            evidence=TyreArtifactEvidence.EXPLORATORY,
            evaluation_fingerprint=None,
            maximum_prediction_age_laps=(maximum_prediction_age_laps),
            maximum_degradation_seconds=(maximum_degradation_seconds),
        )

    def build_from_synthetic_evaluation(
        self,
        result: TyreHistoricalEvaluationResult,
        *,
        maximum_prediction_age_laps: float = 80.0,
        maximum_degradation_seconds: float = 30.0,
    ) -> TyreModelArtifact:
        if (
            result.fitted_model.linear_result.pooled_fit.summary.adjusted_dataset_fingerprint
            != result.training_dataset_fingerprint
        ):
            raise TyreArtifactError("Evaluation training provenance mismatch.")

        return self._build(
            result.fitted_model,
            result.selected_kind,
            evidence=(TyreArtifactEvidence.SYNTHETIC_EVALUATION),
            evaluation_fingerprint=result.fingerprint(),
            maximum_prediction_age_laps=(maximum_prediction_age_laps),
            maximum_degradation_seconds=(maximum_degradation_seconds),
        )

    def _build(
        self,
        fitted: TyreCompoundNonlinearResult,
        kind: TyreDegradationModelKind,
        *,
        evidence: TyreArtifactEvidence,
        evaluation_fingerprint: str | None,
        maximum_prediction_age_laps: float,
        maximum_degradation_seconds: float,
    ) -> TyreModelArtifact:
        entries: list[TyreArtifactCurve] = []

        for compound in sorted(
            DRY_TYRE_COMPOUNDS,
            key=lambda item: item.value,
        ):
            if kind == TyreDegradationModelKind.LINEAR:
                linear_estimate = fitted.linear_result.estimate_for(compound)

                linear_fit = linear_estimate.fit

                if linear_fit is None:
                    raise TyreArtifactError("Required linear compound fit is unavailable.")

                summary = linear_fit.summary
                status_value = linear_estimate.status.value

            else:
                nonlinear_estimate = fitted.estimate_for(compound)

                nonlinear_fit = nonlinear_estimate.fit

                if nonlinear_fit is None:
                    raise TyreArtifactError("Required nonlinear compound fit is unavailable.")

                summary = nonlinear_fit.linear_summary
                status_value = nonlinear_estimate.status.value

            status = TyreArtifactCurveStatus(status_value)

            entries.append(
                TyreArtifactCurve(
                    compound=compound,
                    status=status,
                    curve=fitted.curve_for(
                        compound,
                        kind,
                    ),
                    minimum_observed_age_laps=(summary.minimum_observed_age_laps),
                    maximum_observed_age_laps=(summary.maximum_observed_age_laps),
                    training_observations=(summary.training_observations),
                    training_stints=summary.training_stints,
                    training_races=summary.training_races,
                    training_dataset_fingerprint=(summary.adjusted_dataset_fingerprint),
                )
            )

        return TyreModelArtifact(
            model_kind=kind,
            evidence=evidence,
            fitted_model_fingerprint=fitted.fingerprint(),
            training_dataset_fingerprint=(
                fitted.linear_result.pooled_fit.summary.adjusted_dataset_fingerprint
            ),
            curves=tuple(entries),
            evaluation_fingerprint=evaluation_fingerprint,
            maximum_prediction_age_laps=(maximum_prediction_age_laps),
            maximum_degradation_seconds=(maximum_degradation_seconds),
        )
