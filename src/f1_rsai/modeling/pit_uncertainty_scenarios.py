"""Joint uncertainty scenarios for race strategy forecasts."""

from dataclasses import dataclass
from itertools import product
from math import fsum, isclose, prod

from f1_rsai.modeling.pit_strategy_contract import validate_identifier
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitProbabilityEvidence,
    PitScenarioDistribution,
    PitScenarioProbability,
    PitUncertaintyError,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitScenarioFactors:
    """Joint perturbations relative to a deterministic forecast."""

    degradation_multiplier: float = 1.0
    compound_offset_multiplier: float = 1.0
    fuel_multiplier: float = 1.0
    track_evolution_multiplier: float = 1.0
    pit_loss_position: float = 0.0
    traffic_multiplier: float = 1.0
    additional_lap_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            (
                "degradation_multiplier",
                self.degradation_multiplier,
            ),
            (
                "compound_offset_multiplier",
                self.compound_offset_multiplier,
            ),
            ("fuel_multiplier", self.fuel_multiplier),
            (
                "track_evolution_multiplier",
                self.track_evolution_multiplier,
            ),
            ("traffic_multiplier", self.traffic_multiplier),
        ):
            validate_finite_number(
                name,
                value,
                minimum=0.0,
                maximum=10.0,
            )

        validate_finite_number(
            "pit_loss_position",
            self.pit_loss_position,
            minimum=-1.0,
            maximum=1.0,
        )

        validate_finite_number(
            "additional_lap_seconds",
            self.additional_lap_seconds,
            minimum=-30.0,
            maximum=30.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "degradation_multiplier": self.degradation_multiplier,
            "compound_offset_multiplier": self.compound_offset_multiplier,
            "fuel_multiplier": self.fuel_multiplier,
            "track_evolution_multiplier": self.track_evolution_multiplier,
            "pit_loss_position": self.pit_loss_position,
            "traffic_multiplier": self.traffic_multiplier,
            "additional_lap_seconds": self.additional_lap_seconds,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())

    def combine(
        self,
        other: "PitScenarioFactors",
    ) -> "PitScenarioFactors":
        """Compose multiplicative and additive perturbations."""

        return PitScenarioFactors(
            degradation_multiplier=(self.degradation_multiplier * other.degradation_multiplier),
            compound_offset_multiplier=(
                self.compound_offset_multiplier * other.compound_offset_multiplier
            ),
            fuel_multiplier=(self.fuel_multiplier * other.fuel_multiplier),
            track_evolution_multiplier=(
                self.track_evolution_multiplier * other.track_evolution_multiplier
            ),
            pit_loss_position=(self.pit_loss_position + other.pit_loss_position),
            traffic_multiplier=(self.traffic_multiplier * other.traffic_multiplier),
            additional_lap_seconds=fsum(
                (
                    self.additional_lap_seconds,
                    other.additional_lap_seconds,
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class PitJointScenario:
    """One complete joint uncertainty scenario."""

    probability: PitScenarioProbability
    factors: PitScenarioFactors

    def __post_init__(self) -> None:
        if not isinstance(
            self.probability,
            PitScenarioProbability,
        ):
            raise PitUncertaintyError("Invalid scenario probability.")

        if not isinstance(
            self.factors,
            PitScenarioFactors,
        ):
            raise PitUncertaintyError("Invalid scenario factors.")

    @property
    def scenario_id(self) -> str:
        return self.probability.scenario_id

    def payload(self) -> dict[str, object]:
        return {
            "probability": self.probability.payload(),
            "factors": self.factors.payload(),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitScenarioSet:
    """Shared joint scenarios for comparable strategy evaluations."""

    scenarios: tuple[PitJointScenario, ...]
    evidence: PitProbabilityEvidence = PitProbabilityEvidence.ASSUMED
    generation_method: str = "explicit_joint"

    def __post_init__(self) -> None:
        if not isinstance(self.scenarios, tuple):
            raise PitUncertaintyError("Joint scenarios must be a tuple.")

        if not self.scenarios:
            raise PitUncertaintyError("Scenario set cannot be empty.")

        for scenario in self.scenarios:
            if not isinstance(scenario, PitJointScenario):
                raise PitUncertaintyError("Invalid joint scenario.")

        validate_identifier(
            "generation_method",
            self.generation_method,
        )

        # Reuse the established probability validation contract.
        _ = self.distribution

    @property
    def distribution(self) -> PitScenarioDistribution:
        return PitScenarioDistribution(
            scenarios=tuple(scenario.probability for scenario in self.scenarios),
            evidence=self.evidence,
        )

    @property
    def ordered_scenarios(
        self,
    ) -> tuple[PitJointScenario, ...]:
        return tuple(
            sorted(
                self.scenarios,
                key=lambda item: item.scenario_id,
            )
        )

    def scenario_for(
        self,
        scenario_id: str,
    ) -> PitJointScenario:
        for scenario in self.scenarios:
            if scenario.scenario_id == scenario_id:
                return scenario

        raise PitUncertaintyError(f"Unknown joint scenario: {scenario_id}")

    def payload(self) -> dict[str, object]:
        return {
            "scenarios": [scenario.payload() for scenario in self.ordered_scenarios],
            "distribution_fingerprint": (self.distribution.fingerprint()),
            "generation_method": self.generation_method,
            "probabilities_calibrated": False,
            "joint_dependence_calibrated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitScenarioAxis:
    """A discrete uncertainty axis with explicit probability weights."""

    axis_id: str
    alternatives: tuple[PitJointScenario, ...]

    def __post_init__(self) -> None:
        validate_identifier(
            "axis_id",
            self.axis_id,
        )

        if "|" in self.axis_id or "=" in self.axis_id:
            raise PitUncertaintyError("Axis identifiers cannot contain separators.")

        if not isinstance(self.alternatives, tuple):
            raise PitUncertaintyError("Axis alternatives must be a tuple.")

        if not self.alternatives:
            raise PitUncertaintyError("Scenario axis cannot be empty.")

        for alternative in self.alternatives:
            if not isinstance(
                alternative,
                PitJointScenario,
            ):
                raise PitUncertaintyError("Invalid axis alternative.")

            if "|" in alternative.scenario_id or "=" in alternative.scenario_id:
                raise PitUncertaintyError("Alternative identifiers cannot contain separators.")

        PitScenarioDistribution(tuple(alternative.probability for alternative in self.alternatives))

    def payload(self) -> dict[str, object]:
        return {
            "axis_id": self.axis_id,
            "alternatives": [
                alternative.payload()
                for alternative in sorted(
                    self.alternatives,
                    key=lambda item: item.scenario_id,
                )
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitScenarioGenerator:
    """Generate bounded Cartesian products of independent axes."""

    def __init__(
        self,
        *,
        maximum_scenarios: int = 10_000,
    ) -> None:
        validate_integer(
            "maximum_scenarios",
            maximum_scenarios,
            minimum=1,
        )

        self.maximum_scenarios = maximum_scenarios

    def generate(
        self,
        axes: tuple[PitScenarioAxis, ...],
        *,
        evidence: PitProbabilityEvidence = (PitProbabilityEvidence.ASSUMED),
    ) -> PitScenarioSet:
        if not isinstance(axes, tuple):
            raise PitUncertaintyError("Scenario axes must be a tuple.")

        for axis in axes:
            if not isinstance(axis, PitScenarioAxis):
                raise PitUncertaintyError("Invalid scenario axis.")

        identifiers = [axis.axis_id for axis in axes]

        if len(set(identifiers)) != len(identifiers):
            raise PitUncertaintyError("Duplicate scenario axis.")

        ordered_axes = tuple(
            sorted(
                axes,
                key=lambda item: item.axis_id,
            )
        )

        scenario_count = prod(len(axis.alternatives) for axis in ordered_axes)

        if scenario_count > self.maximum_scenarios:
            raise PitUncertaintyError("Scenario generation budget exceeded.")

        if not ordered_axes:
            return PitScenarioSet(
                scenarios=(
                    PitJointScenario(
                        PitScenarioProbability(
                            "nominal",
                            1.0,
                        ),
                        PitScenarioFactors(),
                    ),
                ),
                evidence=evidence,
                generation_method="nominal",
            )

        alternatives = tuple(
            tuple(
                sorted(
                    axis.alternatives,
                    key=lambda item: item.scenario_id,
                )
            )
            for axis in ordered_axes
        )

        generated: list[PitJointScenario] = []

        for combination in product(*alternatives):
            factors = PitScenarioFactors()
            identifiers = []
            probabilities: list[float] = []

            for axis, alternative in zip(
                ordered_axes,
                combination,
                strict=True,
            ):
                factors = factors.combine(alternative.factors)

                identifiers.append(f"{axis.axis_id}={alternative.scenario_id}")

                probabilities.append(
                    alternative.probability.probability
                    / fsum(item.probability.probability for item in axis.alternatives)
                )

            probability = prod(probabilities)

            if probability <= 0:
                raise PitUncertaintyError("Scenario probability underflow.")

            generated.append(
                PitJointScenario(
                    probability=PitScenarioProbability(
                        "|".join(identifiers),
                        probability,
                    ),
                    factors=factors,
                )
            )

        if len(generated) != scenario_count:
            raise PitUncertaintyError("Generated scenario count mismatch.")

        result = PitScenarioSet(
            scenarios=tuple(generated),
            evidence=evidence,
            generation_method="independent_axes",
        )

        if not isclose(
            result.distribution.total_probability,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise PitUncertaintyError("Generated probabilities are not conserved.")

        return result
