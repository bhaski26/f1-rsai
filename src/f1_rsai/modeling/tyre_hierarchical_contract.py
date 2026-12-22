"""Contracts for hierarchical tyre degradation modeling."""

from dataclasses import asdict, dataclass, field
from enum import StrEnum

from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
    TyreDegradationModelKind,
    degradation_fingerprint,
    validate_digest,
    validate_finite_number,
    validate_integer,
)

TYRE_HIERARCHICAL_VERSION = "1.0.0"


class TyreHierarchyLevel(StrEnum):
    CIRCUIT = "circuit"
    DRIVER = "driver"


class TyreHierarchyStatus(StrEnum):
    ESTIMATED = "estimated"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNKNOWN_GROUP = "unknown_group"


@dataclass(frozen=True, slots=True)
class TyreRaceCircuit:
    season: int
    round_number: int
    circuit_id: str

    def __post_init__(self) -> None:
        validate_integer(
            "season",
            self.season,
            minimum=1950,
        )

        validate_integer(
            "round_number",
            self.round_number,
            minimum=1,
        )

        if (
            not isinstance(self.circuit_id, str)
            or not self.circuit_id
            or self.circuit_id != self.circuit_id.strip()
        ):
            raise TyreDegradationError("Invalid circuit identifier.")

    @property
    def race_key(self) -> tuple[int, int]:
        return self.season, self.round_number

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TyreCircuitInventory:
    source_dataset_fingerprint: str
    races: tuple[TyreRaceCircuit, ...]

    def __post_init__(self) -> None:
        validate_digest(
            "source_dataset_fingerprint",
            self.source_dataset_fingerprint,
        )

        if not self.races:
            raise TyreDegradationError("Circuit inventory cannot be empty.")

        keys = tuple(race.race_key for race in self.races)

        if keys != tuple(sorted(set(keys))):
            raise TyreDegradationError("Circuit inventory must be unique and ordered.")

    def circuit_for(
        self,
        race_key: tuple[int, int],
    ) -> str:
        for race in self.races:
            if race.race_key == race_key:
                return race.circuit_id

        raise TyreDegradationError(f"Missing circuit mapping for race {race_key}.")

    def payload(self) -> dict[str, object]:
        return {
            "version": TYRE_HIERARCHICAL_VERSION,
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "races": [race.payload() for race in self.races],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreHierarchicalConfig:
    baseline_configuration: TyreCompoundNonlinearConfig = field(
        default_factory=TyreCompoundNonlinearConfig
    )

    model_kind: TyreDegradationModelKind = TyreDegradationModelKind.LINEAR

    minimum_circuit_races: int = 2
    minimum_circuit_stints: int = 5
    minimum_circuit_observations: int = 30

    minimum_driver_races: int = 3
    minimum_driver_stints: int = 5
    minimum_driver_observations: int = 30

    circuit_regularization: float = 10.0
    driver_regularization: float = 10.0

    maximum_absolute_adjustment: float = 0.5

    maximum_iterations: int = 1000
    convergence_tolerance: float = 1e-10

    maximum_prediction_age_laps: float = 80.0
    maximum_degradation_seconds: float = 30.0

    allow_extrapolation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(
            self.baseline_configuration,
            TyreCompoundNonlinearConfig,
        ):
            raise TyreDegradationError("Invalid hierarchical baseline configuration.")

        if not isinstance(
            self.model_kind,
            TyreDegradationModelKind,
        ):
            raise TyreDegradationError("Invalid hierarchical model kind.")

        for name in (
            "minimum_circuit_races",
            "minimum_circuit_stints",
            "minimum_circuit_observations",
            "minimum_driver_races",
            "minimum_driver_stints",
            "minimum_driver_observations",
            "maximum_iterations",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        for name in (
            "circuit_regularization",
            "driver_regularization",
            "maximum_absolute_adjustment",
            "convergence_tolerance",
            "maximum_prediction_age_laps",
            "maximum_degradation_seconds",
        ):
            value = getattr(self, name)

            validate_finite_number(name, value)

            if value <= 0:
                raise TyreDegradationError(f"{name} must be positive.")

        if self.convergence_tolerance >= 1:
            raise TyreDegradationError("Convergence tolerance must be below one.")

        if type(self.allow_extrapolation) is not bool:
            raise TyreDegradationError("allow_extrapolation must be a boolean.")

        if (
            self.minimum_circuit_stints < self.minimum_circuit_races
            or self.minimum_circuit_observations < self.minimum_circuit_stints
        ):
            raise TyreDegradationError("Inconsistent circuit evidence thresholds.")

        if (
            self.minimum_driver_stints < self.minimum_driver_races
            or self.minimum_driver_observations < self.minimum_driver_stints
        ):
            raise TyreDegradationError("Inconsistent driver evidence thresholds.")

        if (
            self.maximum_prediction_age_laps
            > self.baseline_configuration.nonlinear_configuration.maximum_supported_age_laps
        ):
            raise TyreDegradationError("Prediction age exceeds baseline supported domain.")

    def payload(self) -> dict[str, object]:
        payload = asdict(self)

        payload["version"] = TYRE_HIERARCHICAL_VERSION

        payload["baseline_configuration"] = self.baseline_configuration.payload()

        payload["model_kind"] = self.model_kind.value

        return payload

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class TyreHierarchyEffect:
    level: TyreHierarchyLevel
    compound: TyreDegradationCompound
    group_id: str
    status: TyreHierarchyStatus

    training_races: int
    training_stints: int
    training_observations: int

    adjustment_seconds_per_lap: float

    def __post_init__(self) -> None:
        if not isinstance(
            self.level,
            TyreHierarchyLevel,
        ):
            raise TyreDegradationError("Invalid hierarchy level.")

        if self.compound not in DRY_TYRE_COMPOUNDS:
            raise TyreDegradationError("Unsupported hierarchical compound.")

        if not isinstance(
            self.status,
            TyreHierarchyStatus,
        ):
            raise TyreDegradationError("Invalid hierarchy status.")

        if (
            not isinstance(self.group_id, str)
            or not self.group_id
            or self.group_id != self.group_id.strip()
        ):
            raise TyreDegradationError("Invalid hierarchy group identifier.")

        for name in (
            "training_races",
            "training_stints",
            "training_observations",
        ):
            validate_integer(
                name,
                getattr(self, name),
            )

        if not (self.training_races <= self.training_stints <= self.training_observations):
            raise TyreDegradationError("Inconsistent hierarchy evidence.")

        validate_finite_number(
            "adjustment_seconds_per_lap",
            self.adjustment_seconds_per_lap,
        )

        if self.status != TyreHierarchyStatus.ESTIMATED and self.adjustment_seconds_per_lap != 0:
            raise TyreDegradationError("Unsupported effects must have zero adjustment.")

        if self.status == TyreHierarchyStatus.ESTIMATED and self.training_races == 0:
            raise TyreDegradationError("Estimated effect requires training evidence.")

        if self.status == TyreHierarchyStatus.UNKNOWN_GROUP and self.training_observations != 0:
            raise TyreDegradationError("Unknown group cannot contain training evidence.")

    @property
    def key(self) -> tuple[str, str, str]:
        return (
            self.level.value,
            self.compound.value,
            self.group_id,
        )

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TyreHierarchicalFitSummary:
    training_observations: int
    training_stints: int
    training_races: int

    baseline_weighted_rmse_seconds: float
    hierarchical_weighted_rmse_seconds: float

    baseline_objective: float
    hierarchical_objective: float

    iterations: int
    converged: bool

    def __post_init__(self) -> None:
        for name in (
            "training_observations",
            "training_stints",
            "training_races",
            "iterations",
        ):
            validate_integer(
                name,
                getattr(self, name),
                minimum=1,
            )

        if not (self.training_races <= self.training_stints <= self.training_observations):
            raise TyreDegradationError("Invalid hierarchical training inventory.")

        for name in (
            "baseline_weighted_rmse_seconds",
            "hierarchical_weighted_rmse_seconds",
            "baseline_objective",
            "hierarchical_objective",
        ):
            validate_finite_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if type(self.converged) is not bool:
            raise TyreDegradationError("Invalid convergence flag.")

        if not self.converged:
            raise TyreDegradationError("Unconverged hierarchical fit is invalid.")

        if self.hierarchical_objective > self.baseline_objective + 1e-9:
            raise TyreDegradationError("Hierarchy increased the training objective.")

    def payload(self) -> dict[str, object]:
        payload = asdict(self)

        payload["metrics_scope"] = "training_only"

        return payload
