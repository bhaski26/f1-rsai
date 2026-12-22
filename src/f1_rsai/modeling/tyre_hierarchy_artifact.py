"""Portable hierarchical tyre inference artifacts."""

from dataclasses import dataclass

from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
)
from f1_rsai.modeling.tyre_degradation_math import (
    marginal_degradation_rate,
    relative_degradation,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreHierarchyEffect,
    TyreHierarchyLevel,
    TyreHierarchyStatus,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalFitResult,
    TyreHierarchicalPrediction,
)

TYRE_HIERARCHY_ARTIFACT_VERSION = 1


class TyreHierarchyDomainError(TyreDegradationError):
    """Prediction exceeds the supported hierarchical model domain."""


@dataclass(frozen=True, slots=True)
class TyreHierarchyCurve:
    compound: TyreDegradationCompound
    curve: TyreDegradationCurve

    minimum_observed_age_laps: float
    maximum_observed_age_laps: float

    def __post_init__(self) -> None:
        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported hierarchical compound.")

        validate_finite_number(
            "minimum_observed_age_laps",
            self.minimum_observed_age_laps,
            minimum=0.0,
        )

        validate_finite_number(
            "maximum_observed_age_laps",
            self.maximum_observed_age_laps,
            minimum=self.minimum_observed_age_laps,
        )

    def payload(self) -> dict[str, object]:
        return {
            "compound": self.compound.value,
            "curve": self.curve.payload(),
            "minimum_observed_age_laps": (self.minimum_observed_age_laps),
            "maximum_observed_age_laps": (self.maximum_observed_age_laps),
        }


@dataclass(frozen=True, slots=True)
class TyreHierarchyArtifact:
    model_fingerprint: str
    adjusted_dataset_fingerprint: str
    configuration_fingerprint: str
    circuit_inventory_fingerprint: str

    model_kind: TyreDegradationModelKind

    maximum_prediction_age_laps: float
    maximum_degradation_seconds: float
    maximum_absolute_adjustment: float

    allow_extrapolation: bool

    curves: tuple[TyreHierarchyCurve, ...]
    effects: tuple[TyreHierarchyEffect, ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("model_fingerprint", self.model_fingerprint),
            (
                "adjusted_dataset_fingerprint",
                self.adjusted_dataset_fingerprint,
            ),
            (
                "configuration_fingerprint",
                self.configuration_fingerprint,
            ),
            (
                "circuit_inventory_fingerprint",
                self.circuit_inventory_fingerprint,
            ),
        ):
            validate_digest(name, value)

        if not isinstance(
            self.model_kind,
            TyreDegradationModelKind,
        ):
            raise TyreDegradationError("Invalid hierarchical model family.")

        if type(self.allow_extrapolation) is not bool:
            raise TyreDegradationError("Invalid extrapolation configuration.")

        validate_finite_number(
            "maximum_prediction_age_laps",
            self.maximum_prediction_age_laps,
            minimum=1.0,
        )

        validate_finite_number(
            "maximum_degradation_seconds",
            self.maximum_degradation_seconds,
            minimum=0.001,
        )

        validate_finite_number(
            "maximum_absolute_adjustment",
            self.maximum_absolute_adjustment,
            minimum=0.0,
        )

        expected = tuple(
            sorted(
                DRY_TYRE_COMPOUNDS,
                key=lambda compound: compound.value,
            )
        )

        actual = tuple(entry.compound for entry in self.curves)

        if actual != expected:
            raise TyreDegradationError("Invalid hierarchical curve inventory.")

        for entry in self.curves:
            if entry.curve.kind != self.model_kind:
                raise TyreDegradationError("Hierarchical curve family mismatch.")

        keys = tuple(effect.key for effect in self.effects)

        if keys != tuple(sorted(set(keys))):
            raise TyreDegradationError("Duplicate or unordered hierarchy effects.")

        for effect in self.effects:
            if effect.compound not in DRY_TYRE_COMPOUNDS:
                raise TyreDegradationError("Invalid hierarchy effect compound.")

            if effect.status == TyreHierarchyStatus.UNKNOWN_GROUP:
                raise TyreDegradationError("Unknown effects must not be persisted.")

            if abs(effect.adjustment_seconds_per_lap) > self.maximum_absolute_adjustment + 1e-12:
                raise TyreDegradationError("Hierarchy adjustment exceeds configured limit.")

            entry = self.curve_for(effect.compound)

            lower_bound = -min(
                self.maximum_absolute_adjustment,
                marginal_degradation_rate(
                    entry.curve,
                    0.0,
                )
                / 2.0,
            )

            if effect.adjustment_seconds_per_lap < lower_bound - 1e-12:
                raise TyreDegradationError("Hierarchy effect violates monotonicity bounds.")

    @property
    def deployment_authorized(self) -> bool:
        return False

    def curve_for(
        self,
        compound: TyreDegradationCompound,
    ) -> TyreHierarchyCurve:
        for entry in self.curves:
            if entry.compound == compound:
                return entry

        raise TyreDegradationError(f"Unsupported hierarchy compound: {compound}.")

    def effect_for(
        self,
        level: TyreHierarchyLevel,
        compound: TyreDegradationCompound,
        group_id: str,
    ) -> TyreHierarchyEffect:
        if not isinstance(level, TyreHierarchyLevel):
            raise TyreDegradationError("Invalid hierarchy level.")

        self.curve_for(compound)

        if not isinstance(group_id, str) or not group_id.strip():
            raise TyreDegradationError("Hierarchy group identifier is required.")

        for effect in self.effects:
            if (
                effect.level == level
                and effect.compound == compound
                and effect.group_id == group_id
            ):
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

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": TYRE_HIERARCHY_ARTIFACT_VERSION,
            "model_fingerprint": self.model_fingerprint,
            "adjusted_dataset_fingerprint": (self.adjusted_dataset_fingerprint),
            "configuration_fingerprint": (self.configuration_fingerprint),
            "circuit_inventory_fingerprint": (self.circuit_inventory_fingerprint),
            "model_kind": self.model_kind.value,
            "maximum_prediction_age_laps": (self.maximum_prediction_age_laps),
            "maximum_degradation_seconds": (self.maximum_degradation_seconds),
            "maximum_absolute_adjustment": (self.maximum_absolute_adjustment),
            "allow_extrapolation": self.allow_extrapolation,
            "curves": [entry.payload() for entry in self.curves],
            "effects": [effect.payload() for effect in self.effects],
            "historically_validated": False,
            "causal_driver_effects_established": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())

    def predict(
        self,
        compound: TyreDegradationCompound,
        *,
        driver_id: str,
        circuit_id: str,
        tyre_age_laps: float,
        reference_age_laps: float,
    ) -> TyreHierarchicalPrediction:
        entry = self.curve_for(compound)

        validate_finite_number("reference_age_laps", reference_age_laps, minimum=0.0)
        validate_finite_number("tyre_age_laps", tyre_age_laps, minimum=reference_age_laps)
        if tyre_age_laps > self.maximum_prediction_age_laps:
            raise TyreHierarchyDomainError("Hierarchy prediction exceeds maximum age.")

        validate_finite_number(
            "reference_age_laps",
            reference_age_laps,
            minimum=0.0,
            maximum=self.maximum_prediction_age_laps,
        )

        validate_finite_number(
            "tyre_age_laps",
            tyre_age_laps,
            minimum=reference_age_laps,
            maximum=self.maximum_prediction_age_laps,
        )

        extrapolated = (
            reference_age_laps < entry.minimum_observed_age_laps
            or tyre_age_laps > entry.maximum_observed_age_laps
        )

        if extrapolated and not self.allow_extrapolation:
            raise TyreHierarchyDomainError("Hierarchy prediction outside observed age domain.")

        circuit_effect = self.effect_for(
            TyreHierarchyLevel.CIRCUIT,
            compound,
            circuit_id,
        )

        driver_effect = self.effect_for(
            TyreHierarchyLevel.DRIVER,
            compound,
            driver_id,
        )

        adjustment = (
            circuit_effect.adjustment_seconds_per_lap + driver_effect.adjustment_seconds_per_lap
        )

        baseline = relative_degradation(
            entry.curve,
            tyre_age_laps,
            reference_age_laps=reference_age_laps,
        )

        elapsed = tyre_age_laps - reference_age_laps

        degradation = baseline + elapsed * adjustment

        marginal = (
            marginal_degradation_rate(
                entry.curve,
                tyre_age_laps,
            )
            + adjustment
        )

        if degradation < -1e-12 or marginal < -1e-12:
            raise TyreDegradationError("Negative hierarchical degradation.")

        degradation = max(0.0, degradation)
        marginal = max(0.0, marginal)

        if degradation > self.maximum_degradation_seconds:
            raise TyreHierarchyDomainError("Hierarchy prediction exceeds maximum degradation.")

        validate_finite_number(
            "degradation_seconds",
            degradation,
            minimum=0.0,
            maximum=self.maximum_degradation_seconds,
        )

        validate_finite_number(
            "marginal_rate_seconds_per_lap",
            marginal,
            minimum=0.0,
        )

        return TyreHierarchicalPrediction(
            compound=compound,
            driver_id=driver_id,
            circuit_id=circuit_id,
            tyre_age_laps=tyre_age_laps,
            reference_age_laps=reference_age_laps,
            baseline_degradation_seconds=baseline,
            circuit_effect=circuit_effect,
            driver_effect=driver_effect,
            degradation_seconds=degradation,
            marginal_rate_seconds_per_lap=marginal,
            extrapolated=extrapolated,
            model_fingerprint=self.model_fingerprint,
        )


class TyreHierarchyArtifactBuilder:
    """Freeze fitted hierarchy parameters for offline inference."""

    def build(
        self,
        model: TyreHierarchicalFitResult,
    ) -> TyreHierarchyArtifact:
        config = model.configuration

        entries: list[TyreHierarchyCurve] = []

        for compound in sorted(
            DRY_TYRE_COMPOUNDS,
            key=lambda item: item.value,
        ):
            curve = model.baseline.curve_for(
                compound,
                config.model_kind,
            )

            if config.model_kind == TyreDegradationModelKind.LINEAR:
                linear = model.baseline.linear_result.estimate_for(compound)

                if linear.fit is None:
                    raise TyreDegradationError("Missing linear hierarchy evidence.")

                summary = linear.fit.summary

            else:
                nonlinear = model.baseline.estimate_for(compound)

                if nonlinear.fit is None:
                    raise TyreDegradationError("Missing nonlinear hierarchy evidence.")

                summary = nonlinear.fit.linear_summary

            entries.append(
                TyreHierarchyCurve(
                    compound=compound,
                    curve=curve,
                    minimum_observed_age_laps=float(summary.minimum_observed_age_laps),
                    maximum_observed_age_laps=float(summary.maximum_observed_age_laps),
                )
            )

        return TyreHierarchyArtifact(
            model_fingerprint=model.fingerprint(),
            adjusted_dataset_fingerprint=(model.adjusted_dataset_fingerprint),
            configuration_fingerprint=config.fingerprint(),
            circuit_inventory_fingerprint=(model.circuit_inventory.fingerprint()),
            model_kind=config.model_kind,
            maximum_prediction_age_laps=(config.maximum_prediction_age_laps),
            maximum_degradation_seconds=(config.maximum_degradation_seconds),
            maximum_absolute_adjustment=(config.maximum_absolute_adjustment),
            allow_extrapolation=config.allow_extrapolation,
            curves=tuple(entries),
            effects=model.effects,
        )
