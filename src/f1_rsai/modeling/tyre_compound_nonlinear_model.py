"""Evidence-gated compound-specific nonlinear tyre degradation."""

from dataclasses import dataclass, field

from f1_rsai.modeling.tyre_compound_model import (
    TyreCompoundFitConfig,
    TyreCompoundFitResult,
    TyreCompoundFitStatus,
    TyreCompoundModel,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
    validate_digest,
    validate_integer,
)
from f1_rsai.modeling.tyre_nonlinear_contract import (
    TyreNonlinearFitConfig,
    TyreNonlinearFitResult,
)
from f1_rsai.modeling.tyre_nonlinear_model import (
    TyreNonlinearModel,
)

TYRE_COMPOUND_NONLINEAR_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class TyreCompoundNonlinearConfig:
    nonlinear_configuration: TyreNonlinearFitConfig = field(default_factory=TyreNonlinearFitConfig)
    allow_pooled_fallback: bool = True
    minimum_distinct_training_ages: int = 6

    def __post_init__(self) -> None:
        if not isinstance(
            self.nonlinear_configuration,
            TyreNonlinearFitConfig,
        ):
            raise TyreDegradationError("Invalid nonlinear configuration.")

        if type(self.allow_pooled_fallback) is not bool:
            raise TyreDegradationError("allow_pooled_fallback must be boolean.")

        validate_integer(
            "minimum_distinct_training_ages",
            self.minimum_distinct_training_ages,
            minimum=3,
        )

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_COMPOUND_NONLINEAR_VERSION,
            "nonlinear_configuration": (self.nonlinear_configuration.payload()),
            "allow_pooled_fallback": self.allow_pooled_fallback,
            "minimum_distinct_training_ages": (self.minimum_distinct_training_ages),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreCompoundNonlinearEstimate:
    compound: TyreDegradationCompound
    status: TyreCompoundFitStatus
    distinct_training_ages: int
    supported_breakpoints: tuple[int, ...]
    subset_fingerprint: str | None
    fit: TyreNonlinearFitResult | None
    fallback_reason: str | None

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported nonlinear compound.")

        if not isinstance(
            self.status,
            TyreCompoundFitStatus,
        ):
            raise TyreDegradationError("Invalid nonlinear compound status.")

        validate_integer(
            "distinct_training_ages",
            self.distinct_training_ages,
        )

        for breakpoint in self.supported_breakpoints:
            validate_integer(
                "breakpoint",
                breakpoint,
                minimum=1,
            )

        if self.supported_breakpoints != tuple(sorted(set(self.supported_breakpoints))):
            raise TyreDegradationError("Breakpoints must be unique and ordered.")

        if self.subset_fingerprint is not None:
            validate_digest(
                "subset_fingerprint",
                self.subset_fingerprint,
            )

        if self.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC:
            if (
                self.fit is None
                or self.subset_fingerprint is None
                or not self.supported_breakpoints
                or self.fallback_reason is not None
            ):
                raise TyreDegradationError("Invalid compound-specific nonlinear estimate.")

            if self.fit.adjusted_dataset_fingerprint != self.subset_fingerprint:
                raise TyreDegradationError("Nonlinear subset provenance mismatch.")

        else:
            if not self.fallback_reason:
                raise TyreDegradationError("Non-specific estimate requires an evidence reason.")

            if self.status == TyreCompoundFitStatus.POOLED_FALLBACK and self.fit is None:
                raise TyreDegradationError("Pooled fallback requires a fit.")

            if self.status == TyreCompoundFitStatus.UNAVAILABLE and self.fit is not None:
                raise TyreDegradationError("Unavailable estimate cannot contain a fit.")

    def curve_for(
        self,
        kind: TyreDegradationModelKind,
    ) -> TyreDegradationCurve:
        if self.fit is None:
            raise TyreDegradationError(f"No nonlinear fit available for {self.compound.value}.")

        if kind == TyreDegradationModelKind.LINEAR:
            raise TyreDegradationError("Use the compound result for linear curves.")

        return self.fit.candidate(kind).curve

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "status": self.status.value,
            "distinct_training_ages": self.distinct_training_ages,
            "supported_breakpoints": list(self.supported_breakpoints),
            "subset_fingerprint": self.subset_fingerprint,
            "fallback_reason": self.fallback_reason,
            "fit": (self.fit.payload() if self.fit is not None else None),
        }


@dataclass(frozen=True, slots=True)
class TyreCompoundNonlinearResult:
    configuration: TyreCompoundNonlinearConfig
    linear_result: TyreCompoundFitResult
    pooled_fit: TyreNonlinearFitResult
    estimates: tuple[TyreCompoundNonlinearEstimate, ...]

    def __post_init__(self) -> None:
        compounds = tuple(estimate.compound for estimate in self.estimates)

        expected = tuple(
            sorted(
                DRY_TYRE_COMPOUNDS,
                key=lambda item: item.value,
            )
        )

        if compounds != expected:
            raise TyreDegradationError("Nonlinear compound inventory mismatch.")

        if (
            self.pooled_fit.adjusted_dataset_fingerprint
            != self.linear_result.adjusted_dataset_fingerprint
        ):
            raise TyreDegradationError("Pooled dataset provenance mismatch.")

        if self.pooled_fit.configuration != self.configuration.nonlinear_configuration:
            raise TyreDegradationError("Pooled nonlinear configuration mismatch.")

        if (
            self.linear_result.configuration.linear_configuration
            != self.configuration.nonlinear_configuration.selection
        ):
            raise TyreDegradationError("Linear selection configuration mismatch.")

        for estimate in self.estimates:
            if (
                estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK
                and estimate.fit != self.pooled_fit
            ):
                raise TyreDegradationError("Nonlinear pooled fallback provenance mismatch.")

            if (
                estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK
                and not self.configuration.allow_pooled_fallback
            ):
                raise TyreDegradationError("Pooled fallback is disabled.")

            if (
                estimate.fit is not None
                and estimate.fit.configuration != self.configuration.nonlinear_configuration
            ):
                raise TyreDegradationError("Compound nonlinear configuration mismatch.")

            if estimate.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC:
                linear = self.linear_result.estimate_for(estimate.compound)

                if (
                    linear.status != TyreCompoundFitStatus.COMPOUND_SPECIFIC
                    or linear.fit is None
                    or estimate.fit is None
                ):
                    raise TyreDegradationError(
                        "Nonlinear fit requires compound-specific " "linear evidence."
                    )

                if estimate.fit.linear_summary != linear.fit.summary:
                    raise TyreDegradationError("Compound training inventory mismatch.")

    def estimate_for(
        self,
        compound: TyreDegradationCompound,
    ) -> TyreCompoundNonlinearEstimate:
        for estimate in self.estimates:
            if estimate.compound == compound:
                return estimate

        raise TyreDegradationError(f"Unsupported compound: {compound}.")

    def curve_for(
        self,
        compound: TyreDegradationCompound,
        kind: TyreDegradationModelKind,
    ) -> TyreDegradationCurve:
        if kind == TyreDegradationModelKind.LINEAR:
            return self.linear_result.estimate_for(compound).curve

        return self.estimate_for(compound).curve_for(kind)

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_COMPOUND_NONLINEAR_VERSION,
            "configuration": self.configuration.payload(),
            "linear_result": self.linear_result.payload(),
            "pooled_fit": self.pooled_fit.payload(),
            "estimates": [estimate.payload() for estimate in self.estimates],
            "champion_selected": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


def compound_subset(
    dataset: AdjustedTyreDataset,
    compound: TyreDegradationCompound,
) -> AdjustedTyreDataset | None:
    if compound not in DRY_TYRE_COMPOUNDS:
        raise TyreDegradationError("Unsupported compound subset.")

    observations = tuple(
        row for row in dataset.observations if row.observation.compound == compound
    )

    if not observations:
        return None

    return AdjustedTyreDataset(
        source_dataset_fingerprint=(dataset.source_dataset_fingerprint),
        feature_dataset_fingerprint=(dataset.feature_dataset_fingerprint),
        extraction_fingerprint=(dataset.extraction_fingerprint),
        configuration_fingerprint=(dataset.configuration_fingerprint),
        observations=observations,
    )


def supported_breakpoints(
    ages: tuple[int, ...],
    configuration: TyreNonlinearFitConfig,
) -> tuple[int, ...]:
    """Identify breakpoints with sufficient observations on both sides."""

    for age in ages:
        validate_integer(
            "training_age",
            age,
            minimum=1,
        )

    minimum = configuration.minimum_cliff_side_observations

    return tuple(
        breakpoint
        for breakpoint in range(
            configuration.minimum_cliff_age_laps,
            configuration.maximum_cliff_age_laps + 1,
        )
        if (
            sum(age <= breakpoint for age in ages) >= minimum
            and sum(age > breakpoint for age in ages) >= minimum
        )
    )


class TyreCompoundNonlinearModel:
    """Fit nonlinear candidates independently when evidence permits."""

    def __init__(
        self,
        configuration: TyreCompoundNonlinearConfig | None = None,
    ) -> None:
        self.configuration = configuration or TyreCompoundNonlinearConfig()

    def fit(
        self,
        dataset: AdjustedTyreDataset,
    ) -> TyreCompoundNonlinearResult:
        configuration = self.configuration
        nonlinear_config = configuration.nonlinear_configuration

        linear_result = TyreCompoundModel(
            TyreCompoundFitConfig(
                linear_configuration=nonlinear_config.selection,
                allow_pooled_fallback=(configuration.allow_pooled_fallback),
            )
        ).fit(dataset)

        nonlinear_model = TyreNonlinearModel(nonlinear_config)

        pooled_fit = nonlinear_model.fit(dataset)

        estimates: list[TyreCompoundNonlinearEstimate] = []

        for compound in sorted(
            DRY_TYRE_COMPOUNDS,
            key=lambda item: item.value,
        ):
            linear = linear_result.estimate_for(compound)
            subset = compound_subset(dataset, compound)

            ages: tuple[int, ...] = ()
            breakpoints: tuple[int, ...] = ()
            subset_fingerprint: str | None = None

            reason: str | None = None
            fit: TyreNonlinearFitResult | None = None

            if subset is not None:
                subset_fingerprint = subset.fingerprint

            if subset is None:
                reason = "missing_compound_observations"

            elif linear.status != TyreCompoundFitStatus.COMPOUND_SPECIFIC or linear.fit is None:
                reason = "insufficient_linear_training_evidence"

            else:
                excluded = {item.row_key for item in linear.fit.summary.excluded}

                ages = tuple(
                    row.observation.tyre_age_laps
                    for row in subset.observations
                    if row.row_key not in excluded
                )

                breakpoints = supported_breakpoints(
                    ages,
                    nonlinear_config,
                )

                if len(set(ages)) < configuration.minimum_distinct_training_ages:
                    reason = "insufficient_distinct_training_ages"

                elif not breakpoints:
                    reason = "insufficient_breakpoint_support"

                else:
                    # Numerical or optimization failures must propagate.
                    fit = nonlinear_model.fit(subset)

            if fit is not None:
                status = TyreCompoundFitStatus.COMPOUND_SPECIFIC

            elif configuration.allow_pooled_fallback:
                fit = pooled_fit
                status = TyreCompoundFitStatus.POOLED_FALLBACK

            else:
                status = TyreCompoundFitStatus.UNAVAILABLE

            estimates.append(
                TyreCompoundNonlinearEstimate(
                    compound=compound,
                    status=status,
                    distinct_training_ages=len(set(ages)),
                    supported_breakpoints=breakpoints,
                    subset_fingerprint=subset_fingerprint,
                    fit=fit,
                    fallback_reason=reason,
                )
            )

        return TyreCompoundNonlinearResult(
            configuration=configuration,
            linear_result=linear_result,
            pooled_fit=pooled_fit,
            estimates=tuple(estimates),
        )
