"""Deterministic research reports derived from verified strategy evidence."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from html import escape
from typing import Literal

from pydantic import StrictBool, model_validator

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
from f1_rsai.modeling.race_live_strategy import (
    LiveStrategyDecision,
    LiveStrategyScore,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_mid_race_scenarios import (
    MidRaceScenarioConfig,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_strategy_explanation import (
    Probability,
    StrategyExplanation,
    verify_strategy_explanation,
)
from f1_rsai.modeling.race_strategy_sensitivity import (
    REFERENCE_SCENARIO_ID,
    StrategySensitivityReport,
    verify_strategy_sensitivity,
)


class ParameterChange(TelemetryModel):
    parameter: NonEmptyString
    reference: FiniteMeasurement
    case: FiniteMeasurement


class CaseReport(TelemetryModel):
    case_id: NonEmptyString
    evidence_fingerprint: ArtifactDigest
    monte_carlo_fingerprint: ArtifactDigest
    changes: tuple[ParameterChange, ...]
    recommendation_id: NonEmptyString
    reference_eligible: StrictBool
    reference_position_gain: FiniteMeasurement
    reference_risk_adjusted_gain: FiniteMeasurement
    reference_finish_probability: Probability


class RobustScoreReport(TelemetryModel):
    alternative_id: NonEmptyString
    scenario_count: PositiveInteger
    eligible_scenario_count: NonNegativeInteger
    winning_scenario_count: NonNegativeInteger
    minimum_expected_position_gain: FiniteMeasurement
    maximum_expected_position_gain: FiniteMeasurement
    minimum_risk_adjusted_gain: FiniteMeasurement
    minimum_finish_probability: Probability
    maximum_deterioration_probability: Probability
    maximum_eligible_regret: NonNegativeMeasurement | None

    @model_validator(mode="after")
    def validate_score(self) -> RobustScoreReport:
        if not (
            self.winning_scenario_count <= self.eligible_scenario_count <= self.scenario_count
            and self.minimum_expected_position_gain <= self.maximum_expected_position_gain
        ):
            raise RaceSimulationError("Invalid robustness summary.")
        return self


class SensitivityReportSummary(TelemetryModel):
    sensitivity_fingerprint: ArtifactDigest
    decision_fingerprint: ArtifactDigest
    reference_recommendation_id: NonEmptyString
    robust_recommendation_id: NonEmptyString
    scenarios: tuple[CaseReport, ...]
    policies: tuple[CaseReport, ...]
    robust_ranking: tuple[RobustScoreReport, ...]

    @model_validator(mode="after")
    def validate_summary(self) -> SensitivityReportSummary:
        if (
            not self.scenarios
            or self.scenarios[0].case_id != REFERENCE_SCENARIO_ID
            or self.scenarios[0].changes
            or self.scenarios[0].recommendation_id != self.reference_recommendation_id
            or not self.robust_ranking
            or self.robust_ranking[0].alternative_id != self.robust_recommendation_id
            or any(score.scenario_count != len(self.scenarios) for score in self.robust_ranking)
        ):
            raise RaceSimulationError("Invalid sensitivity report reference.")
        return self


class StrategyReport(TelemetryModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    explanation: StrategyExplanation
    sensitivity: SensitivityReportSummary | None = None
    deployment_authorized: Literal[False] = False

    @model_validator(mode="after")
    def validate_report(self) -> StrategyReport:
        summary = self.sensitivity

        if summary is not None:
            identities = {item.alternative_id for item in self.explanation.alternatives}

            if (
                summary.decision_fingerprint != self.explanation.decision_fingerprint
                or summary.reference_recommendation_id
                != self.explanation.recommended_alternative_id
                or {item.alternative_id for item in summary.robust_ranking} != identities
                or len(summary.robust_ranking) != len(identities)
                or any(
                    case.recommendation_id not in identities
                    for case in (
                        *summary.scenarios,
                        *summary.policies,
                    )
                )
            ):
                raise RaceSimulationError("Sensitivity summary does not match the explanation.")

        return self

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))

    def markdown(self) -> str:
        return render_strategy_report(self)

    def markdown_fingerprint(self) -> str:
        return sha256(self.markdown().encode("utf-8")).hexdigest()


def _scenario_parameters(
    configuration: MidRaceScenarioConfig,
) -> dict[str, float]:
    values = asdict(configuration)
    events = values.pop("event_configuration")

    return {
        **{key: float(value) for key, value in values.items()},
        **{f"event_configuration.{key}": float(value) for key, value in events.items()},
    }


def _changes(
    reference: dict[str, float],
    case: dict[str, float],
) -> tuple[ParameterChange, ...]:
    if reference.keys() != case.keys():
        raise RaceSimulationError("Sensitivity parameter sets disagree.")

    return tuple(
        ParameterChange(
            parameter=key,
            reference=reference[key],
            case=case[key],
        )
        for key in sorted(reference)
        if reference[key] != case[key]
    )


def _case_report(
    identity: str,
    fingerprint: str,
    monte_carlo_fingerprint: str,
    changes: tuple[ParameterChange, ...],
    recommendation: str,
    score: LiveStrategyScore,
) -> CaseReport:
    return CaseReport(
        case_id=identity,
        evidence_fingerprint=fingerprint,
        monte_carlo_fingerprint=monte_carlo_fingerprint,
        changes=changes,
        recommendation_id=recommendation,
        reference_eligible=score.eligible,
        reference_position_gain=score.expected_position_gain,
        reference_risk_adjusted_gain=score.risk_adjusted_gain,
        reference_finish_probability=score.finish_probability,
    )


def _summarize(
    decision: LiveStrategyDecision,
    sensitivity: StrategySensitivityReport,
) -> SensitivityReportSummary:
    reference = sensitivity.reference_recommendation_id

    parameters = _scenario_parameters(decision.monte_carlo.scenario_configuration)

    scenarios = tuple(
        _case_report(
            item.scenario_id,
            item.fingerprint(),
            item.monte_carlo.fingerprint(),
            _changes(
                parameters,
                _scenario_parameters(item.monte_carlo.scenario_configuration),
            ),
            item.recommended_alternative_id,
            item.score_for(reference),
        )
        for item in sensitivity.scenario_assessments
    )

    policy_parameters = {key: float(value) for key, value in asdict(decision.policy).items()}

    policies = tuple(
        _case_report(
            item.case.policy_id,
            item.fingerprint(),
            item.monte_carlo_fingerprint,
            _changes(
                policy_parameters,
                {key: float(value) for key, value in asdict(item.case.policy).items()},
            ),
            item.recommended_alternative_id,
            next(score for score in item.ranking if score.alternative_id == reference),
        )
        for item in sensitivity.policy_assessments
    )

    return SensitivityReportSummary(
        sensitivity_fingerprint=sensitivity.fingerprint(),
        decision_fingerprint=decision.fingerprint(),
        reference_recommendation_id=reference,
        robust_recommendation_id=(sensitivity.robust_recommendation_id),
        scenarios=scenarios,
        policies=policies,
        robust_ranking=tuple(
            RobustScoreReport.model_validate(asdict(score)) for score in sensitivity.robust_ranking
        ),
    )


def build_strategy_report(
    view: TelemetryView,
    decision: LiveStrategyDecision,
    simulator: MidRaceMonteCarloSimulator,
    explanation: StrategyExplanation,
    *,
    sensitivity: StrategySensitivityReport | None = None,
    inference: HierarchicalRaceInferenceAdapter | None = None,
) -> StrategyReport:
    """Never produce a report from unverified upstream assertions."""

    verify_strategy_explanation(
        view,
        decision,
        simulator,
        explanation,
        inference=inference,
    )

    summary = None

    if sensitivity is not None:
        verify_strategy_sensitivity(
            view,
            decision,
            simulator,
            sensitivity,
            inference=inference,
        )

        summary = _summarize(
            decision,
            sensitivity,
        )

    return StrategyReport(
        explanation=explanation,
        sensitivity=summary,
    )


def verify_strategy_report(
    view: TelemetryView,
    decision: LiveStrategyDecision,
    simulator: MidRaceMonteCarloSimulator,
    report: StrategyReport,
    *,
    sensitivity: StrategySensitivityReport | None = None,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    expected = build_strategy_report(
        view,
        decision,
        simulator,
        report.explanation,
        sensitivity=sensitivity,
        inference=inference,
    )

    if report != expected:
        raise RaceSimulationError("Strategy report cannot be reproduced.")

    if expected_fingerprint is not None and expected_fingerprint != report.fingerprint():
        raise RaceSimulationError("Strategy report fingerprint mismatch.")


def _safe(value: str) -> str:
    clean = escape(
        "".join(ch if ch.isprintable() else " " for ch in value),
        quote=False,
    )

    special = chr(92) + chr(96) + "*_{}[]#!|~"

    return "".join(chr(92) + ch if ch in special else ch for ch in clean)


def _number(value: float | None) -> str:
    return "unavailable" if value is None else str(value)


def _render_cases(
    lines: list[str],
    cases: tuple[CaseReport, ...],
) -> None:
    for case in cases:
        lines.extend(
            (
                (
                    f"- **{_safe(case.case_id)}:** "
                    f"recommendation {_safe(case.recommendation_id)};"
                    f" original choice eligible: {case.reference_eligible};"
                    f" expected gain {case.reference_position_gain:.3f};"
                    f" risk-adjusted gain "
                    f"{case.reference_risk_adjusted_gain:.3f};"
                    f" finish frequency "
                    f"{case.reference_finish_probability:.2%}."
                ),
                f"  - Evidence: {case.evidence_fingerprint}",
            )
        )

        for change in case.changes:
            lines.append(f"  - {_safe(change.parameter)}: " f"{change.reference} -> {change.case}")


def render_strategy_report(
    report: StrategyReport,
) -> str:
    """Render a structured report without new inference or invented claims."""

    explanation = report.explanation
    observed = explanation.features.observed

    driver = observed.driver_for(explanation.driver_id)

    timing = driver.timing.current_value
    tyre = driver.tyre.current_value
    surface = observed.weather.surface.current_value

    control = observed.control_for("session")

    condition = None if control is None else control.condition.current_value

    lines = [
        "# Race strategy recommendation",
        "",
        (f"- Session: " f"{_safe(observed.configuration.session.session_key)}"),
        (f"- Circuit: " f"{_safe(explanation.features.circuit_id)}"),
        f"- Driver: {_safe(explanation.driver_id)}",
        f"- Availability cutoff: {observed.cutoff_ms} ms",
        (f"- Completed laps: " f"{_number(None if timing is None else timing.completed_laps)}"),
        (f"- Observed position: " f"{_number(None if timing is None else timing.position)}"),
        (
            f"- Tyre: "
            f"{tyre.compound.value if tyre is not None else 'unavailable'};"
            f" age {_number(None if tyre is None else tyre.age_laps)} laps"
        ),
        (f"- Surface: " f"{surface.value if surface is not None else 'unavailable'}"),
        (f"- Race control: " f"{condition.value if condition is not None else 'unavailable'}"),
        (
            f"- Timing status: {driver.timing.status.value};"
            f" tyre status: {driver.tyre.status.value};"
            f" surface status: {observed.weather.surface.status.value}"
        ),
        "",
        "## Reference recommendation",
        "",
        f"**{_safe(explanation.recommended_alternative_id)}**",
        f"- Selection reason: {_safe(explanation.selection_reason)}",
        f"- Paired simulation trials: {explanation.trial_count}",
        (
            f"- Search truncated: {explanation.candidate_search_truncated};"
            f" rejected candidates: {explanation.rejected_candidate_count}"
        ),
        f"- Deterioration penalty: {explanation.deterioration_penalty}",
        "",
        "## Evaluated alternatives",
    ]

    operators = {
        "ge": ">=",
        "le": "<=",
        "gt": ">",
    }

    for item in explanation.alternatives:
        outcomes = item.outcomes
        position = outcomes.position

        lines.extend(
            (
                "",
                f"### Rank {item.rank}: {_safe(item.alternative_id)}",
                (
                    f"- Eligible: {item.eligible};"
                    f" risk-adjusted gain: {item.risk_adjusted_gain:.3f}"
                ),
                (
                    f"- Mean position: {position.mean:.3f};"
                    f" empirical P05/P50/P95:"
                    f" {position.p05:.3f}/{position.p50:.3f}/{position.p95:.3f}"
                ),
                (f"- Position mean standard error: " f"{_number(position.standard_error)}"),
                (
                    f"- Simulated finish: {outcomes.finish_probability:.2%};"
                    f" classified: {outcomes.classified_probability:.2%};"
                    f" win: {outcomes.win_probability:.2%};"
                    f" podium: {outcomes.podium_probability:.2%}"
                ),
                (
                    f"- Trials without a future stop: "
                    f"{outcomes.no_future_stop_count}/{explanation.trial_count}"
                ),
            )
        )

        if outcomes.first_future_stop_lap is not None:
            stop_lap = outcomes.first_future_stop_lap

            lines.append(
                f"- First future stop (conditional on a stop):"
                f" mean lap {stop_lap.mean:.3f};"
                f" {stop_lap.sample_count} trials."
            )

        if not item.initial_remaining_plan:
            lines.append("- No initial planned stop; adaptive stops may still occur.")

        for stop in item.initial_remaining_plan:
            lines.append(
                f"- Initial plan: pit lap {stop.pit_lap},"
                f" {stop.compound.value},"
                f" tyre set {_safe(stop.tyre_set_id)}."
            )

        for gate in item.policy_gates:
            lines.append(
                f"- Policy {_safe(gate.code)}:"
                f" {gate.actual} {operators[gate.operator]}"
                f" {gate.threshold} - "
                f"{'PASS' if gate.passed else 'FAIL'}."
            )

        paired = item.paired_positions

        if paired is not None:
            lines.append(
                f"- Paired mean position gain:"
                f" {paired.position_gain.mean:.3f};"
                f" improved {paired.improvement_probability:.2%};"
                f" unchanged {paired.unchanged_probability:.2%};"
                f" worsened {paired.deterioration_probability:.2%}."
            )

        attribution = item.time_attribution

        if attribution is not None:
            lines.extend(
                (
                    (
                        f"- Comparable completed-distance pairs:"
                        f" {attribution.comparable_trial_count};"
                        f" excluded nonfinish:"
                        f" {attribution.excluded_nonfinish_count};"
                        f" excluded distance:"
                        f" {attribution.excluded_distance_count}."
                    ),
                    (
                        "- Mean clock gain "
                        "(baseline minus alternative, seconds):"
                        f" {_number(attribution.mean_time_gain_seconds)}."
                    ),
                )
            )

            for factor in attribution.mean_factor_gains:
                lines.append(f"  - {_safe(factor.factor.value)}:" f" {factor.seconds:+.6f} s")

    lines.extend(
        (
            "",
            "## Sensitivity",
        )
    )

    summary = report.sensitivity

    if summary is None:
        lines.append("No sensitivity assessment supplied.")

    else:
        lines.extend(
            (
                (f"- Robust choice: " f"**{_safe(summary.robust_recommendation_id)}**"),
                "The robust choice is separate from the original recommendation.",
                ("Scenario win fractions are descriptive counts, " "not forecast probabilities."),
                "",
                "### Future scenario cases",
            )
        )

        _render_cases(
            lines,
            summary.scenarios,
        )

        lines.extend(
            (
                "",
                "### Robustness across tested cases",
            )
        )

        for score in summary.robust_ranking:
            lines.append(
                f"- {_safe(score.alternative_id)}:"
                f" eligible in"
                f" {score.eligible_scenario_count}/{score.scenario_count};"
                f" ranked first in"
                f" {score.winning_scenario_count}/{score.scenario_count};"
                f" worst expected gain"
                f" {score.minimum_expected_position_gain:.3f};"
                f" worst risk-adjusted gain"
                f" {score.minimum_risk_adjusted_gain:.3f};"
                f" minimum finish frequency"
                f" {score.minimum_finish_probability:.2%};"
                f" maximum deterioration frequency"
                f" {score.maximum_deterioration_probability:.2%};"
                f" maximum eligible regret"
                f" {_number(score.maximum_eligible_regret)}."
            )

        lines.extend(
            (
                "",
                "### Policy-only what-if cases",
            )
        )

        if not summary.policies:
            lines.append("None supplied.")

        _render_cases(
            lines,
            summary.policies,
        )

        lines.append(f"- Sensitivity fingerprint: " f"{summary.sensitivity_fingerprint}")

    lines.extend(
        (
            "",
            "## Provenance and research limitations",
            f"- Assumption source: {_safe(explanation.assumption_source)}",
            f"- Telemetry view: {observed.view_fingerprint}",
            f"- Features: {explanation.features.fingerprint()}",
            f"- Decision: {explanation.decision_fingerprint}",
            f"- Checkpoint: {explanation.checkpoint_fingerprint}",
            f"- Monte Carlo: {explanation.monte_carlo_fingerprint}",
            f"- Engine: {explanation.engine_fingerprint}",
            f"- Model: {explanation.model_fingerprint}",
            f"- Policy: {explanation.policy_fingerprint}",
            f"- Explanation: {explanation.fingerprint()}",
            f"- Report: {report.fingerprint()}",
        )
    )

    lines.extend(f"- Assumption: {_safe(assumption)}" for assumption in explanation.assumptions)

    lines.extend(
        (
            "",
            (
                "Simulation frequencies and empirical quantiles "
                "are conditional on the research model."
            ),
            "Clock attribution is accounting, not proof of causation.",
            "Historical calibration has not been established.",
            "**Production deployment authorization: false.**",
        )
    )

    return "\n".join(lines) + "\n"
