"""Compound-specific tyre degradation estimation."""

from dataclasses import dataclass, field
from enum import StrEnum

from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    degradation_fingerprint,
    validate_digest,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
    TyreLinearFitResult,
)
from f1_rsai.modeling.tyre_linear_model import (
    TyreLinearModel,
)

TYRE_COMPOUND_MODEL_VERSION = "1.0.0"


class TyreCompoundFitStatus(StrEnum):
    COMPOUND_SPECIFIC = "compound_specific"
    POOLED_FALLBACK = "pooled_fallback"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class TyreCompoundFitConfig:
    linear_configuration: TyreLinearFitConfig = field(default_factory=TyreLinearFitConfig)
    allow_pooled_fallback: bool = True

    def __post_init__(self) -> None:
        if not isinstance(
            self.linear_configuration,
            TyreLinearFitConfig,
        ):
            raise TyreDegradationError("Invalid linear fitting configuration.")

        if type(self.allow_pooled_fallback) is not bool:
            raise TyreDegradationError("allow_pooled_fallback must be a boolean.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_COMPOUND_MODEL_VERSION,
            "linear_configuration": (self.linear_configuration.payload()),
            "allow_pooled_fallback": self.allow_pooled_fallback,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreCompoundEstimate:
    compound: TyreDegradationCompound
    status: TyreCompoundFitStatus
    source_observations: int
    training_observations: int
    training_stints: int
    training_races: int
    fit: TyreLinearFitResult | None

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported compound.")

        for value in (
            self.source_observations,
            self.training_observations,
            self.training_stints,
            self.training_races,
        ):
            if type(value) is not int or value < 0:
                raise TyreDegradationError("Invalid compound evidence count.")

        if not (
            self.training_races
            <= self.training_stints
            <= self.training_observations
            <= self.source_observations
        ):
            raise TyreDegradationError("Inconsistent compound evidence counts.")

        if self.status == TyreCompoundFitStatus.UNAVAILABLE:
            if self.fit is not None:
                raise TyreDegradationError("Unavailable estimate cannot contain a fit.")
        elif self.fit is None:
            raise TyreDegradationError("Available estimate requires a fit.")

        if self.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC and self.fit is not None:
            summary = self.fit.summary

            if (
                summary.training_observations != self.training_observations
                or summary.training_stints != self.training_stints
                or summary.training_races != self.training_races
            ):
                raise TyreDegradationError("Compound fit evidence mismatch.")

    @property
    def curve(self) -> TyreDegradationCurve:
        if self.fit is None:
            raise TyreDegradationError(f"No estimate available for {self.compound.value}.")

        return self.fit.curve

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "status": self.status.value,
            "source_observations": self.source_observations,
            "training_observations": self.training_observations,
            "training_stints": self.training_stints,
            "training_races": self.training_races,
            "fit": (self.fit.payload() if self.fit is not None else None),
        }


@dataclass(frozen=True, slots=True)
class TyreCompoundFitResult:
    configuration: TyreCompoundFitConfig
    adjusted_dataset_fingerprint: str
    pooled_fit: TyreLinearFitResult
    estimates: tuple[TyreCompoundEstimate, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "adjusted_dataset_fingerprint",
            self.adjusted_dataset_fingerprint,
        )

        compounds = tuple(estimate.compound for estimate in self.estimates)

        if len(compounds) != len(DRY_TYRE_COMPOUNDS) or frozenset(compounds) != DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Compound estimate inventory mismatch.")

        if (
            self.pooled_fit.summary.adjusted_dataset_fingerprint
            != self.adjusted_dataset_fingerprint
        ):
            raise TyreDegradationError("Pooled fit provenance mismatch.")

        for estimate in self.estimates:
            if (
                estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK
                and estimate.fit != self.pooled_fit
            ):
                raise TyreDegradationError("Pooled fallback provenance mismatch.")

    def estimate_for(
        self,
        compound: TyreDegradationCompound,
    ) -> TyreCompoundEstimate:
        for estimate in self.estimates:
            if estimate.compound == compound:
                return estimate

        raise TyreDegradationError(f"Unsupported compound: {compound}.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_COMPOUND_MODEL_VERSION,
            "configuration": self.configuration.payload(),
            "adjusted_dataset_fingerprint": (self.adjusted_dataset_fingerprint),
            "pooled_fit": self.pooled_fit.payload(),
            "estimates": [estimate.payload() for estimate in self.estimates],
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class TyreCompoundModel:
    """Fit independent dry-compound curves when evidence permits."""

    def __init__(
        self,
        configuration: TyreCompoundFitConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreCompoundFitConfig()

    def fit(
        self,
        dataset: AdjustedTyreDataset,
    ) -> TyreCompoundFitResult:
        if any(row.observation.compound not in DRY_TYRE_COMPOUNDS for row in dataset.observations):
            raise TyreDegradationError("Compound model requires dry-tyre observations.")

        config = self.configuration.linear_configuration
        model = TyreLinearModel(config)
        pooled_fit = model.fit(dataset)

        estimates: list[TyreCompoundEstimate] = []

        for compound in sorted(
            DRY_TYRE_COMPOUNDS,
            key=lambda item: item.value,
        ):
            observations = tuple(
                row for row in dataset.observations if row.observation.compound == compound
            )

            training_observations = 0
            training_stints = 0
            training_races = 0
            fitted: TyreLinearFitResult | None = None

            status = TyreCompoundFitStatus.UNAVAILABLE

            if observations:
                subset = AdjustedTyreDataset(
                    source_dataset_fingerprint=(dataset.source_dataset_fingerprint),
                    feature_dataset_fingerprint=(dataset.feature_dataset_fingerprint),
                    extraction_fingerprint=(dataset.extraction_fingerprint),
                    configuration_fingerprint=(dataset.configuration_fingerprint),
                    observations=observations,
                )

                retained, _ = model.select_observations(subset)

                training_observations = len(retained)

                training_stints = len({row.observation.identity.stint_key for row in retained})

                training_races = len({row.observation.identity.race_key for row in retained})

                sufficient_evidence = (
                    training_observations >= config.minimum_training_observations
                    and training_stints >= config.minimum_training_stints
                    and training_races >= config.minimum_training_races
                )

                if sufficient_evidence:
                    fitted = model.fit(subset)

                    status = TyreCompoundFitStatus.COMPOUND_SPECIFIC

            if fitted is None and self.configuration.allow_pooled_fallback:
                fitted = pooled_fit
                status = TyreCompoundFitStatus.POOLED_FALLBACK

            estimates.append(
                TyreCompoundEstimate(
                    compound=compound,
                    status=status,
                    source_observations=len(observations),
                    training_observations=training_observations,
                    training_stints=training_stints,
                    training_races=training_races,
                    fit=fitted,
                )
            )

        return TyreCompoundFitResult(
            configuration=self.configuration,
            adjusted_dataset_fingerprint=dataset.fingerprint,
            pooled_fit=pooled_fit,
            estimates=tuple(estimates),
        )
