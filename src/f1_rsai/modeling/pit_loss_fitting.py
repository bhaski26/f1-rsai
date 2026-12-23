"""Robust race-balanced fitting of empirical pit-loss profiles."""

from dataclasses import dataclass
from statistics import median

from f1_rsai.modeling.pit_loss_contract import (
    SUPPORTED_PIT_CONDITIONS,
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
    PitLossError,
    PitLossEvidence,
    validate_pit_condition,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    validate_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitLossObservation:
    """One observed pit stop with explicitly supplied reference time."""

    season: int
    round_number: int
    circuit_id: str
    driver_id: str
    race_lap: int
    condition: PitTrackCondition
    components: PitLossComponents

    def __post_init__(self) -> None:
        validate_integer("season", self.season, minimum=1950)
        validate_integer(
            "round_number",
            self.round_number,
            minimum=1,
        )
        validate_integer("race_lap", self.race_lap, minimum=1)

        validate_identifier("circuit_id", self.circuit_id)
        validate_identifier("driver_id", self.driver_id)
        validate_pit_condition(self.condition)

        if not isinstance(self.components, PitLossComponents):
            raise PitLossError("Invalid observation components.")

    @property
    def race_key(self) -> tuple[int, int]:
        return self.season, self.round_number

    @property
    def row_key(self) -> tuple[int, int, str, int]:
        return (
            self.season,
            self.round_number,
            self.driver_id,
            self.race_lap,
        )

    def payload(self) -> dict[str, object]:
        return {
            "season": self.season,
            "round_number": self.round_number,
            "circuit_id": self.circuit_id,
            "driver_id": self.driver_id,
            "race_lap": self.race_lap,
            "condition": self.condition.value,
            "components": self.components.payload(),
        }


@dataclass(frozen=True, slots=True)
class PitLossDataset:
    """Immutable empirical observation collection."""

    observations: tuple[PitLossObservation, ...]
    evidence: PitLossEvidence

    def __post_init__(self) -> None:
        if not isinstance(self.observations, tuple):
            raise PitLossError("Observations must be a tuple.")

        if not self.observations:
            raise PitLossError("Pit-loss dataset cannot be empty.")

        if not isinstance(self.evidence, PitLossEvidence):
            raise PitLossError("Invalid dataset evidence.")

        if self.evidence is PitLossEvidence.ASSUMED:
            raise PitLossError("Assumed evidence is not observational.")

        if any(not isinstance(row, PitLossObservation) for row in self.observations):
            raise PitLossError("Invalid pit-loss observation.")

        keys = [row.row_key for row in self.observations]

        if len(set(keys)) != len(keys):
            raise PitLossError("Duplicate pit-loss observations.")

        race_circuits: dict[tuple[int, int], str] = {}

        for row in self.observations:
            existing = race_circuits.setdefault(
                row.race_key,
                row.circuit_id,
            )

            if existing != row.circuit_id:
                raise PitLossError("Conflicting race circuit identities.")

    def payload(self) -> dict[str, object]:
        return {
            "evidence": self.evidence.value,
            "observations": [
                row.payload()
                for row in sorted(
                    self.observations,
                    key=lambda item: item.row_key,
                )
            ],
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitLossFitConfig:
    """Minimum evidence and robust sensitivity configuration."""

    minimum_races: int = 3
    minimum_observations: int = 10
    minimum_radius_seconds: float = 0.5
    mad_multiplier: float = 3.0

    def __post_init__(self) -> None:
        validate_integer(
            "minimum_races",
            self.minimum_races,
            minimum=1,
        )
        validate_integer(
            "minimum_observations",
            self.minimum_observations,
            minimum=1,
        )
        validate_finite_number(
            "minimum_radius_seconds",
            self.minimum_radius_seconds,
            minimum=0.0,
        )
        validate_finite_number(
            "mad_multiplier",
            self.mad_multiplier,
            minimum=0.0,
        )

    def payload(self) -> dict[str, object]:
        return {
            "minimum_races": self.minimum_races,
            "minimum_observations": self.minimum_observations,
            "minimum_radius_seconds": self.minimum_radius_seconds,
            "mad_multiplier": self.mad_multiplier,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitLossFitSummary:
    """Evidence counts for one fitted condition."""

    condition: PitTrackCondition
    race_count: int
    observation_count: int
    fitted: bool

    def __post_init__(self) -> None:
        validate_pit_condition(self.condition)
        validate_integer("race_count", self.race_count)
        validate_integer("observation_count", self.observation_count)

        if self.race_count > self.observation_count:
            raise PitLossError("Race count exceeds observation count.")

        if not isinstance(self.fitted, bool):
            raise PitLossError("Invalid fitted status.")

    def payload(self) -> dict[str, object]:
        return {
            "condition": self.condition.value,
            "race_count": self.race_count,
            "observation_count": self.observation_count,
            "fitted": self.fitted,
        }


def _race_balanced_components(
    groups: dict[
        tuple[int, int],
        list[PitLossObservation],
    ],
) -> PitLossComponents:
    race_components: list[PitLossComponents] = []

    for rows in groups.values():
        race_components.append(
            PitLossComponents(
                transit_seconds=float(median(row.components.transit_seconds for row in rows)),
                stationary_seconds=float(median(row.components.stationary_seconds for row in rows)),
                delay_seconds=float(median(row.components.delay_seconds for row in rows)),
                reference_seconds=float(median(row.components.reference_seconds for row in rows)),
            )
        )

    return PitLossComponents(
        transit_seconds=float(median(item.transit_seconds for item in race_components)),
        stationary_seconds=float(median(item.stationary_seconds for item in race_components)),
        delay_seconds=float(median(item.delay_seconds for item in race_components)),
        reference_seconds=float(median(item.reference_seconds for item in race_components)),
    )


def _fit_profiles(
    dataset: PitLossDataset,
    circuit_id: str,
    config: PitLossFitConfig,
) -> tuple[
    tuple[PitLossConditionProfile, ...],
    tuple[PitLossFitSummary, ...],
]:
    profiles: list[PitLossConditionProfile] = []
    summaries: list[PitLossFitSummary] = []

    for condition in SUPPORTED_PIT_CONDITIONS:
        rows = [
            row
            for row in dataset.observations
            if row.circuit_id == circuit_id and row.condition is condition
        ]

        groups: dict[
            tuple[int, int],
            list[PitLossObservation],
        ] = {}

        for row in rows:
            groups.setdefault(row.race_key, []).append(row)

        eligible = len(groups) >= config.minimum_races and len(rows) >= config.minimum_observations

        summaries.append(
            PitLossFitSummary(
                condition=condition,
                race_count=len(groups),
                observation_count=len(rows),
                fitted=eligible,
            )
        )

        if not eligible:
            continue

        components = _race_balanced_components(groups)
        nominal = components.net_loss_seconds

        race_absolute_residuals = [
            float(median(abs(row.components.net_loss_seconds - nominal) for row in group))
            for group in groups.values()
        ]

        radius = max(
            config.minimum_radius_seconds,
            config.mad_multiplier * float(median(race_absolute_residuals)),
        )

        profiles.append(
            PitLossConditionProfile(
                condition=condition,
                components=components,
                uncertainty_radius_seconds=radius,
            )
        )

    return tuple(profiles), tuple(summaries)


@dataclass(frozen=True, slots=True)
class PitLossFitResult:
    """Fitted profile bound to its observations and configuration."""

    dataset: PitLossDataset
    configuration: PitLossFitConfig
    circuit_profile: PitLossCircuitProfile
    summaries: tuple[PitLossFitSummary, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, PitLossDataset):
            raise PitLossError("Invalid fitting dataset.")

        if not isinstance(self.configuration, PitLossFitConfig):
            raise PitLossError("Invalid fitting configuration.")

        if not isinstance(
            self.circuit_profile,
            PitLossCircuitProfile,
        ):
            raise PitLossError("Invalid fitted circuit profile.")

        if self.circuit_profile.source_fingerprint != self.dataset.fingerprint():
            raise PitLossError("Fitting dataset provenance mismatch.")

        if self.circuit_profile.evidence is not self.dataset.evidence:
            raise PitLossError("Fitting evidence mismatch.")

        profiles, summaries = _fit_profiles(
            self.dataset,
            self.circuit_profile.circuit_id,
            self.configuration,
        )

        if self.circuit_profile.profiles != profiles:
            raise PitLossError("Fitted profile does not match observations.")

        if self.summaries != summaries:
            raise PitLossError("Fitting summary mismatch.")

    def summary_for(
        self,
        condition: PitTrackCondition,
    ) -> PitLossFitSummary:
        validate_pit_condition(condition)

        for summary in self.summaries:
            if summary.condition is condition:
                return summary

        raise PitLossError("Condition summary unavailable.")

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "dataset_fingerprint": self.dataset.fingerprint(),
            "configuration_fingerprint": (self.configuration.fingerprint()),
            "circuit_profile": self.circuit_profile.payload(),
            "summaries": [summary.payload() for summary in self.summaries],
            "coverage_calibrated": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitLossFitter:
    """Fit circuit-specific profiles without unsupported fallback."""

    def __init__(
        self,
        configuration: PitLossFitConfig | None = None,
    ) -> None:
        self.configuration = configuration if configuration is not None else PitLossFitConfig()

        if not isinstance(self.configuration, PitLossFitConfig):
            raise PitLossError("Invalid fitting configuration.")

    def fit(
        self,
        dataset: PitLossDataset,
        *,
        circuit_id: str,
    ) -> PitLossFitResult:
        if not isinstance(dataset, PitLossDataset):
            raise PitLossError("Invalid fitting dataset.")

        validate_identifier("circuit_id", circuit_id)

        profiles, summaries = _fit_profiles(
            dataset,
            circuit_id,
            self.configuration,
        )

        if not any(profile.condition is PitTrackCondition.GREEN for profile in profiles):
            raise PitLossError("Insufficient green-flag pit-loss evidence.")

        circuit_profile = PitLossCircuitProfile(
            circuit_id=circuit_id,
            profiles=profiles,
            evidence=dataset.evidence,
            source_fingerprint=dataset.fingerprint(),
        )

        return PitLossFitResult(
            dataset=dataset,
            configuration=self.configuration,
            circuit_profile=circuit_profile,
            summaries=summaries,
        )
