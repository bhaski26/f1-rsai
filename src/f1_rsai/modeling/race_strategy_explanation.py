"""Structured, reproducible explanations of verified live strategy decisions."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Literal

from pydantic import (
    Field,
    StrictBool,
    model_validator,
)

from f1_rsai.data.canonical_race import (
    NonEmptyString,
    NonNegativeInteger,
    PositiveInteger,
)
from f1_rsai.data.telemetry_contract import (
    ArtifactDigest,
    FiniteMeasurement,
    NonNegativeMeasurement,
    TelemetryModel,
    telemetry_fingerprint,
)
from f1_rsai.data.telemetry_stream import TelemetryView
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_live_features import LiveFeatureSnapshot
from f1_rsai.modeling.race_live_strategy import (
    BASELINE_ID,
    LiveStrategyDecision,
    LiveStrategyPolicy,
    LiveStrategyScore,
    verify_live_strategy,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_outcome_distribution import (
    SimulationSampleStatistics,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_strategy_attribution import (
    PairedTimeAttribution,
    attribute_paired_time,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    degradation_fingerprint,
)

Probability = Annotated[
    float,
    Field(
        strict=True,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    ),
]

GateOperator = Literal[
    "ge",
    "le",
    "gt",
]

SelectionReason = Literal[
    "baseline_only",
    "no_eligible_alternative",
    "highest_eligible_risk_adjusted_gain",
]


class EmpiricalSummary(TelemetryModel):
    sample_count: PositiveInteger

    mean: FiniteMeasurement

    p05: FiniteMeasurement

    p50: FiniteMeasurement

    p95: FiniteMeasurement

    standard_error: NonNegativeMeasurement | None

    @model_validator(mode="after")
    def validate_summary(self) -> EmpiricalSummary:
        if not self.p05 <= self.p50 <= self.p95:
            raise RaceSimulationError("Empirical quantiles are not ordered.")

        if (self.standard_error is None) != (self.sample_count == 1):
            raise RaceSimulationError("Invalid empirical standard error.")

        return self

    @classmethod
    def from_statistics(
        cls,
        stats: SimulationSampleStatistics,
    ) -> EmpiricalSummary:
        return cls(
            sample_count=stats.sample_count,
            mean=stats.mean,
            p05=stats.quantile(0.05),
            p50=stats.median,
            p95=stats.quantile(0.95),
            standard_error=stats.standard_error,
        )


class PolicyGateEvidence(TelemetryModel):
    code: NonEmptyString

    actual: FiniteMeasurement

    operator: GateOperator

    threshold: FiniteMeasurement

    passed: StrictBool

    @model_validator(mode="after")
    def validate_gate(self) -> PolicyGateEvidence:
        if self.passed != _passes(
            self.actual,
            self.operator,
            self.threshold,
        ):
            raise RaceSimulationError("Policy gate result does not match its operands.")

        return self


def _passes(
    actual: float,
    operator: GateOperator,
    threshold: float,
) -> bool:
    if operator == "ge":
        return actual >= threshold

    if operator == "le":
        return actual <= threshold

    if operator == "gt":
        return actual > threshold

    raise RaceSimulationError("Unsupported policy comparison.")


def _gate(
    code: str,
    actual: float,
    operator: GateOperator,
    threshold: float,
) -> PolicyGateEvidence:
    return PolicyGateEvidence(
        code=code,
        actual=actual,
        operator=operator,
        threshold=threshold,
        passed=_passes(
            actual,
            operator,
            threshold,
        ),
    )


def policy_gate_evidence(
    score: LiveStrategyScore,
    baseline: LiveStrategyScore,
    policy: LiveStrategyPolicy,
) -> tuple[PolicyGateEvidence, ...]:
    """Reproduce the exact Phase 8 eligibility policy, not a surrogate ranking."""

    if score.alternative_id == BASELINE_ID:
        return ()

    return (
        _gate(
            "minimum_expected_position_gain",
            score.expected_position_gain,
            "ge",
            policy.minimum_expected_position_gain,
        ),
        _gate(
            "maximum_deterioration_probability",
            score.deterioration_probability,
            "le",
            policy.maximum_deterioration_probability,
        ),
        _gate(
            "maximum_finish_probability_loss",
            (baseline.finish_probability - score.finish_probability),
            "le",
            policy.maximum_finish_probability_loss,
        ),
        _gate(
            "positive_risk_adjusted_gain",
            score.risk_adjusted_gain,
            "gt",
            0.0,
        ),
    )


class ExplainedPitStop(TelemetryModel):
    pit_lap: PositiveInteger

    tyre_set_id: NonEmptyString

    compound: TyreDegradationCompound


class AlternativeOutcomeEvidence(TelemetryModel):
    position: EmpiricalSummary

    finish_probability: Probability

    classified_probability: Probability

    win_probability: Probability

    podium_probability: Probability

    first_future_stop_lap: EmpiricalSummary | None

    no_future_stop_count: NonNegativeInteger

    @model_validator(mode="after")
    def validate_outcomes(self) -> AlternativeOutcomeEvidence:
        count = 0 if self.first_future_stop_lap is None else self.first_future_stop_lap.sample_count

        if count + self.no_future_stop_count != self.position.sample_count:
            raise RaceSimulationError("Future stop trial counts disagree.")

        if not (
            self.win_probability <= self.podium_probability <= self.finish_probability
            and self.podium_probability <= self.classified_probability
        ):
            raise RaceSimulationError("Outcome probabilities disagree.")

        return self


class PairedPositionEvidence(TelemetryModel):
    position_gain: EmpiricalSummary

    improved_count: NonNegativeInteger

    unchanged_count: NonNegativeInteger

    deteriorated_count: NonNegativeInteger

    improvement_probability: Probability

    unchanged_probability: Probability

    deterioration_probability: Probability

    @model_validator(mode="after")
    def validate_counts(self) -> PairedPositionEvidence:
        if (
            self.improved_count + self.unchanged_count + self.deteriorated_count
            != self.position_gain.sample_count
        ):
            raise RaceSimulationError("Paired position outcome counts disagree.")

        count = self.position_gain.sample_count

        if (
            self.improvement_probability != self.improved_count / count
            or self.unchanged_probability != self.unchanged_count / count
            or self.deterioration_probability != self.deteriorated_count / count
        ):
            raise RaceSimulationError("Paired position probabilities disagree with counts.")

        return self


class ExplainedAlternative(TelemetryModel):
    alternative_id: NonEmptyString

    rank: PositiveInteger

    eligible: StrictBool

    initial_remaining_plan: tuple[
        ExplainedPitStop,
        ...,
    ]

    outcomes: AlternativeOutcomeEvidence

    risk_adjusted_gain: FiniteMeasurement

    policy_gates: tuple[
        PolicyGateEvidence,
        ...,
    ]

    paired_positions: PairedPositionEvidence | None

    time_attribution: PairedTimeAttribution | None

    @model_validator(mode="after")
    def validate_alternative(self) -> ExplainedAlternative:
        laps = tuple(stop.pit_lap for stop in self.initial_remaining_plan)

        if laps != tuple(sorted(set(laps))):
            raise RaceSimulationError("Explained pit plan is not chronological.")

        if self.alternative_id == BASELINE_ID:
            if (
                not self.eligible
                or self.policy_gates
                or self.paired_positions is not None
                or self.time_attribution is not None
                or self.risk_adjusted_gain != 0.0
            ):
                raise RaceSimulationError("Invalid baseline explanation.")

        elif (
            len(self.policy_gates) != 4
            or len({gate.code for gate in self.policy_gates}) != 4
            or self.paired_positions is None
            or self.time_attribution is None
            or self.eligible != all(gate.passed for gate in self.policy_gates)
            or self.paired_positions.position_gain.sample_count
            != self.outcomes.position.sample_count
            or self.time_attribution.trial_count != self.outcomes.position.sample_count
        ):
            raise RaceSimulationError("Invalid paired alternative explanation.")

        return self


class StrategyExplanation(TelemetryModel):
    schema_version: Literal["1.0.0"] = "1.0.0"

    features: LiveFeatureSnapshot

    driver_id: NonEmptyString

    decision_fingerprint: ArtifactDigest

    checkpoint_fingerprint: ArtifactDigest

    monte_carlo_fingerprint: ArtifactDigest

    engine_fingerprint: ArtifactDigest

    model_fingerprint: ArtifactDigest

    policy_fingerprint: ArtifactDigest

    deterioration_penalty: NonNegativeMeasurement

    assumption_source: NonEmptyString

    assumptions: tuple[NonEmptyString, ...]

    candidate_search_truncated: StrictBool

    rejected_candidate_count: NonNegativeInteger

    trial_count: PositiveInteger

    recommended_alternative_id: NonEmptyString

    selection_reason: SelectionReason

    alternatives: tuple[ExplainedAlternative, ...]

    historically_calibrated: Literal[False] = False

    deployment_authorized: Literal[False] = False

    @model_validator(mode="after")
    def validate_explanation(self) -> StrategyExplanation:
        identities = tuple(item.alternative_id for item in self.alternatives)

        if (
            self.driver_id not in self.features.observed.configuration.driver_ids
            or not identities
            or len(set(identities)) != len(identities)
            or BASELINE_ID not in identities
            or identities[0] != self.recommended_alternative_id
            or not self.alternatives[0].eligible
            or tuple(item.rank for item in self.alternatives)
            != tuple(range(1, len(identities) + 1))
            or any(
                item.outcomes.position.sample_count != self.trial_count
                for item in self.alternatives
            )
        ):
            raise RaceSimulationError("Invalid explanation ranking or provenance.")

        ranked = tuple(
            sorted(
                self.alternatives,
                key=lambda item: (
                    not item.eligible,
                    -item.risk_adjusted_gain,
                    -item.outcomes.finish_probability,
                    item.alternative_id,
                ),
            )
        )

        if ranked != self.alternatives:
            raise RaceSimulationError("Explanation alternatives are not in policy order.")

        reason = (
            "baseline_only"
            if len(identities) == 1
            else (
                "no_eligible_alternative"
                if identities[0] == BASELINE_ID
                else "highest_eligible_risk_adjusted_gain"
            )
        )

        if self.selection_reason != reason:
            raise RaceSimulationError("Explanation selection reason is inconsistent.")

        return self

    def alternative_for(
        self,
        alternative_id: str,
    ) -> ExplainedAlternative:
        for item in self.alternatives:
            if item.alternative_id == alternative_id:
                return item

        raise RaceSimulationError("Unknown explained strategy alternative.")

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))


def _explain_alternative(
    decision: LiveStrategyDecision,
    score: LiveStrategyScore,
    baseline: LiveStrategyScore,
    rank: int,
) -> ExplainedAlternative:
    result = decision.monte_carlo

    identity = score.alternative_id

    index = result.alternative_index(identity)

    driver_id = decision.driver_id

    alternative = result.alternatives[index]

    state = alternative.apply(decision.context.checkpoint.state)

    entry = state.vehicle.entry_for(driver_id)

    tyre_sets = {tyre.set_id: tyre.compound for tyre in entry.inventory.sets}

    tyre_sets[entry.vehicle.tyre.set_id] = entry.vehicle.tyre.compound

    plan = tuple(
        ExplainedPitStop(
            pit_lap=stop.pit_lap,
            tyre_set_id=stop.tyre_set_id,
            compound=tyre_sets[stop.tyre_set_id],
        )
        for stop in entry.planned_stops
    )

    distribution = result.distribution_for(
        identity,
        driver_id,
    )

    first_stops: list[float] = []

    for trial in result.trials:
        branch = trial.branches[index]

        initial = branch.initial_state.vehicle.entry_for(driver_id).executed_stops

        final = branch.final_state.vehicle.entry_for(driver_id).executed_stops

        if final[: len(initial)] != initial:
            raise RaceSimulationError("Executed pit-stop history was rewritten.")

        if len(final) > len(initial):
            first_stops.append(float(final[len(initial)].pit_lap))

    outcome = AlternativeOutcomeEvidence(
        position=EmpiricalSummary.from_statistics(distribution.position_statistics),
        finish_probability=distribution.finish_probability,
        classified_probability=distribution.classification_probability,
        win_probability=distribution.win_probability,
        podium_probability=distribution.top_k_probability(3),
        first_future_stop_lap=(
            EmpiricalSummary.from_statistics(SimulationSampleStatistics(tuple(first_stops)))
            if first_stops
            else None
        ),
        no_future_stop_count=(result.trial_count - len(first_stops)),
    )

    paired = None

    attribution = None

    if identity != BASELINE_ID:
        comparison = result.compare(
            BASELINE_ID,
            identity,
            driver_id,
        )

        paired = PairedPositionEvidence(
            position_gain=EmpiricalSummary.from_statistics(comparison.position_gain_statistics),
            improved_count=sum(value > 0 for value in comparison.position_gains),
            unchanged_count=sum(value == 0 for value in comparison.position_gains),
            deteriorated_count=sum(value < 0 for value in comparison.position_gains),
            improvement_probability=comparison.improvement_probability,
            unchanged_probability=(
                sum(value == 0 for value in comparison.position_gains) / result.trial_count
            ),
            deterioration_probability=comparison.deterioration_probability,
        )

        attribution = attribute_paired_time(
            result,
            BASELINE_ID,
            identity,
            driver_id,
        )

    return ExplainedAlternative(
        alternative_id=identity,
        rank=rank,
        eligible=score.eligible,
        initial_remaining_plan=plan,
        outcomes=outcome,
        risk_adjusted_gain=score.risk_adjusted_gain,
        policy_gates=policy_gate_evidence(
            score,
            baseline,
            decision.policy,
        ),
        paired_positions=paired,
        time_attribution=attribution,
    )


def explain_live_strategy(
    view: TelemetryView,
    decision: LiveStrategyDecision,
    simulator: MidRaceMonteCarloSimulator,
    *,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    expected_decision_fingerprint: str | None = None,
) -> StrategyExplanation:
    """Verify the upstream decision before producing evidence or reason codes."""

    verify_live_strategy(
        view,
        decision,
        simulator,
        inference=inference,
        expected_fingerprint=expected_decision_fingerprint,
    )

    result = decision.monte_carlo

    baseline = next(score for score in decision.ranking if score.alternative_id == BASELINE_ID)

    alternatives = tuple(
        _explain_alternative(
            decision,
            score,
            baseline,
            rank,
        )
        for rank, score in enumerate(
            decision.ranking,
            start=1,
        )
    )

    reason: SelectionReason

    if len(alternatives) == 1:
        reason = "baseline_only"

    elif decision.recommended_alternative_id == BASELINE_ID:
        reason = "no_eligible_alternative"

    else:
        reason = "highest_eligible_risk_adjusted_gain"

    return StrategyExplanation(
        features=decision.features,
        driver_id=decision.driver_id,
        decision_fingerprint=decision.fingerprint(),
        checkpoint_fingerprint=(decision.context.checkpoint.fingerprint()),
        monte_carlo_fingerprint=result.fingerprint(),
        engine_fingerprint=result.engine_fingerprint,
        model_fingerprint=result.model_fingerprint,
        policy_fingerprint=degradation_fingerprint(asdict(decision.policy)),
        deterioration_penalty=(decision.policy.deterioration_penalty),
        assumption_source=decision.context.assumption_source,
        assumptions=decision.assumptions,
        candidate_search_truncated=(decision.candidates.truncated),
        rejected_candidate_count=(decision.candidates.rejected_count),
        trial_count=result.trial_count,
        recommended_alternative_id=(decision.recommended_alternative_id),
        selection_reason=reason,
        alternatives=alternatives,
    )


def verify_strategy_explanation(
    view: TelemetryView,
    decision: LiveStrategyDecision,
    simulator: MidRaceMonteCarloSimulator,
    explanation: StrategyExplanation,
    *,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    expected = explain_live_strategy(
        view,
        decision,
        simulator,
        inference=inference,
    )

    if expected != explanation:
        raise RaceSimulationError("Strategy explanation cannot be reproduced.")

    if expected_fingerprint is not None and expected_fingerprint != explanation.fingerprint():
        raise RaceSimulationError("Strategy explanation fingerprint mismatch.")
