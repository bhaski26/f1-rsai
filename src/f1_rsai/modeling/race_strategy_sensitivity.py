"""Controlled future-scenario and decision-policy sensitivity for live strategy."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from f1_rsai.data.telemetry_stream import TelemetryView
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_live_strategy import (
    LiveStrategyDecision,
    LiveStrategyPolicy,
    LiveStrategyScore,
    rank_live_alternatives,
    verify_live_strategy,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloResult,
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_mid_race_scenarios import (
    MidRaceScenarioConfig,
)
from f1_rsai.modeling.race_monte_carlo import (
    MonteCarloBudgetError,
    validate_workload,
)
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    require_identifier,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)

REFERENCE_SCENARIO_ID = "reference"


@dataclass(frozen=True, slots=True)
class ScenarioStressCase:
    """An explicitly supplied future-event configuration, not a probability weight."""

    scenario_id: str

    configuration: MidRaceScenarioConfig

    def __post_init__(self) -> None:
        require_identifier(
            "scenario_id",
            self.scenario_id,
        )

        if self.scenario_id == REFERENCE_SCENARIO_ID:
            raise RaceSimulationError("Reference scenario identity is reserved.")

        if not isinstance(
            self.configuration,
            MidRaceScenarioConfig,
        ):
            raise RaceSimulationError("Invalid stress scenario configuration.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "scenario_id": self.scenario_id,
                "configuration": self.configuration.fingerprint(),
            }
        )


@dataclass(frozen=True, slots=True)
class RiskPolicyCase:
    """A rescoring policy for exactly the same evaluated candidate set."""

    policy_id: str

    policy: LiveStrategyPolicy

    def __post_init__(self) -> None:
        require_identifier(
            "policy_id",
            self.policy_id,
        )

        if self.policy_id == REFERENCE_SCENARIO_ID:
            raise RaceSimulationError("Reference policy identity is reserved.")

        if not isinstance(
            self.policy,
            LiveStrategyPolicy,
        ):
            raise RaceSimulationError("Invalid risk policy.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "policy_id": self.policy_id,
                "policy": asdict(self.policy),
            }
        )


@dataclass(frozen=True, slots=True)
class SensitivityBudget:
    maximum_stress_cases: int = 8

    maximum_policy_cases: int = 16

    maximum_total_driver_laps: int = 10_000_000

    def __post_init__(self) -> None:
        validate_integer(
            "maximum_stress_cases",
            self.maximum_stress_cases,
        )

        validate_integer(
            "maximum_policy_cases",
            self.maximum_policy_cases,
        )

        validate_integer(
            "maximum_total_driver_laps",
            self.maximum_total_driver_laps,
            minimum=1,
        )

        if self.maximum_stress_cases > 32 or self.maximum_policy_cases > 64:
            raise RaceSimulationError("Sensitivity case limit exceeds hard bounds.")


@dataclass(frozen=True, slots=True)
class ScenarioAssessment:
    scenario_id: str

    monte_carlo: MidRaceMonteCarloResult

    ranking: tuple[LiveStrategyScore, ...]

    @property
    def recommended_alternative_id(self) -> str:
        return self.ranking[0].alternative_id

    def score_for(
        self,
        alternative_id: str,
    ) -> LiveStrategyScore:
        for score in self.ranking:
            if score.alternative_id == alternative_id:
                return score

        raise RaceSimulationError("Unknown stress-scenario alternative.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "scenario_id": self.scenario_id,
                "monte_carlo": self.monte_carlo.fingerprint(),
                "ranking": [asdict(score) for score in self.ranking],
            }
        )


@dataclass(frozen=True, slots=True)
class PolicyAssessment:
    case: RiskPolicyCase

    ranking: tuple[LiveStrategyScore, ...]

    monte_carlo_fingerprint: str

    @property
    def recommended_alternative_id(self) -> str:
        return self.ranking[0].alternative_id

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "case": self.case.fingerprint(),
                "ranking": [asdict(score) for score in self.ranking],
                "monte_carlo_fingerprint": self.monte_carlo_fingerprint,
            }
        )


@dataclass(frozen=True, slots=True)
class RobustAlternativeScore:
    alternative_id: str

    scenario_count: int

    eligible_scenario_count: int

    winning_scenario_count: int

    minimum_expected_position_gain: float

    maximum_expected_position_gain: float

    minimum_risk_adjusted_gain: float

    minimum_finish_probability: float

    maximum_deterioration_probability: float

    maximum_eligible_regret: float | None

    @property
    def eligible_in_all_scenarios(self) -> bool:
        return self.eligible_scenario_count == self.scenario_count

    @property
    def unweighted_winner_fraction(self) -> float:
        """Descriptive fraction of the tested cases; not a forecast probability."""

        return self.winning_scenario_count / self.scenario_count


@dataclass(frozen=True, slots=True)
class StrategySensitivityReport:
    decision_fingerprint: str

    driver_id: str

    budget: SensitivityBudget

    scenario_cases: tuple[ScenarioStressCase, ...]

    policy_cases: tuple[RiskPolicyCase, ...]

    scenario_assessments: tuple[ScenarioAssessment, ...]

    robust_ranking: tuple[RobustAlternativeScore, ...]

    policy_assessments: tuple[PolicyAssessment, ...]

    reference_recommendation_id: str

    planned_driver_lap_workload: int

    @property
    def robust_recommendation_id(self) -> str:
        return self.robust_ranking[0].alternative_id

    @property
    def reference_recommendation_robust(self) -> bool:
        return self.reference_recommendation_id == self.robust_recommendation_id

    @property
    def deployment_authorized(self) -> bool:
        return False

    def scenario_for(
        self,
        scenario_id: str,
    ) -> ScenarioAssessment:
        for assessment in self.scenario_assessments:
            if assessment.scenario_id == scenario_id:
                return assessment

        raise RaceSimulationError("Unknown sensitivity scenario.")

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "version": "1.0.0",
                "decision_fingerprint": self.decision_fingerprint,
                "driver_id": self.driver_id,
                "budget": asdict(self.budget),
                "scenario_cases": [case.fingerprint() for case in self.scenario_cases],
                "policy_cases": [case.fingerprint() for case in self.policy_cases],
                "scenario_assessments": [item.fingerprint() for item in self.scenario_assessments],
                "robust_ranking": [asdict(score) for score in self.robust_ranking],
                "policy_assessments": [item.fingerprint() for item in self.policy_assessments],
                "reference_recommendation_id": (self.reference_recommendation_id),
                "planned_driver_lap_workload": (self.planned_driver_lap_workload),
                "scenario_weighting": ("none_explicit_stress_cases"),
                "historically_calibrated": False,
                "deployment_authorized": False,
            }
        )


def _validate_cases(
    decision: LiveStrategyDecision,
    scenario_cases: tuple[ScenarioStressCase, ...],
    policy_cases: tuple[RiskPolicyCase, ...],
    budget: SensitivityBudget,
) -> int:
    if not isinstance(
        budget,
        SensitivityBudget,
    ):
        raise RaceSimulationError("Invalid sensitivity budget.")

    if not isinstance(scenario_cases, tuple) or not isinstance(policy_cases, tuple):
        raise RaceSimulationError("Sensitivity cases must be immutable tuples.")

    if not scenario_cases and not policy_cases:
        raise RaceSimulationError("At least one sensitivity case is required.")

    if (
        len(scenario_cases) > budget.maximum_stress_cases
        or len(policy_cases) > budget.maximum_policy_cases
    ):
        raise MonteCarloBudgetError("Sensitivity case budget exceeded.")

    if any(not isinstance(case, ScenarioStressCase) for case in scenario_cases):
        raise RaceSimulationError("Invalid stress case.")

    if any(not isinstance(case, RiskPolicyCase) for case in policy_cases):
        raise RaceSimulationError("Invalid policy case.")

    scenario_ids = tuple(case.scenario_id for case in scenario_cases)

    policy_ids = tuple(case.policy_id for case in policy_cases)

    if len(set(scenario_ids)) != len(scenario_ids) or len(set(policy_ids)) != len(policy_ids):
        raise RaceSimulationError("Duplicate sensitivity case identity.")

    configurations = (
        decision.monte_carlo.scenario_configuration.fingerprint(),
        *(case.configuration.fingerprint() for case in scenario_cases),
    )

    if len(set(configurations)) != len(configurations):
        raise RaceSimulationError("Duplicate stress scenario configuration.")

    policy = decision.policy

    for case in policy_cases:
        if (
            case.policy.lookahead_laps != policy.lookahead_laps
            or case.policy.maximum_alternatives != policy.maximum_alternatives
            or case.policy.maximum_checkpoint_lag_ms != policy.maximum_checkpoint_lag_ms
        ):
            raise RaceSimulationError(
                "Policy sensitivity cannot change candidate search or reconciliation."
            )

    policies = (
        policy,
        *(case.policy for case in policy_cases),
    )

    if len(set(policies)) != len(policies):
        raise RaceSimulationError("Duplicate risk policy configuration.")

    workload = validate_workload(
        decision.context.checkpoint.state.vehicle,
        decision.monte_carlo.configuration,
        alternatives=len(decision.candidates.alternatives),
    ) * (1 + len(scenario_cases))

    if workload > budget.maximum_total_driver_laps:
        raise MonteCarloBudgetError("Combined sensitivity driver-lap budget exceeded.")

    return workload


def _stress_runner(
    simulator: MidRaceMonteCarloSimulator,
    case: ScenarioStressCase,
) -> MidRaceMonteCarloSimulator:
    return MidRaceMonteCarloSimulator(
        simulator.engine,
        simulator.model_fingerprint,
        simulator.configuration,
        case.configuration,
    )


def _assess(
    scenario_id: str,
    result: MidRaceMonteCarloResult,
    decision: LiveStrategyDecision,
) -> ScenarioAssessment:
    return ScenarioAssessment(
        scenario_id,
        result,
        rank_live_alternatives(
            result,
            decision.driver_id,
            decision.policy,
        ),
    )


def _robust_ranking(
    assessments: tuple[ScenarioAssessment, ...],
    decision: LiveStrategyDecision,
) -> tuple[RobustAlternativeScore, ...]:
    summaries = []

    for alternative in decision.candidates.alternatives:
        identity = alternative.alternative_id

        scores = tuple(item.score_for(identity) for item in assessments)

        eligible_count = sum(score.eligible for score in scores)

        regret = None

        if eligible_count == len(assessments):
            regret = max(
                (item.ranking[0].risk_adjusted_gain - score.risk_adjusted_gain)
                for item, score in zip(
                    assessments,
                    scores,
                    strict=True,
                )
            )

        summaries.append(
            RobustAlternativeScore(
                alternative_id=identity,
                scenario_count=len(assessments),
                eligible_scenario_count=eligible_count,
                winning_scenario_count=sum(
                    item.recommended_alternative_id == identity for item in assessments
                ),
                minimum_expected_position_gain=min(
                    score.expected_position_gain for score in scores
                ),
                maximum_expected_position_gain=max(
                    score.expected_position_gain for score in scores
                ),
                minimum_risk_adjusted_gain=min(score.risk_adjusted_gain for score in scores),
                minimum_finish_probability=min(score.finish_probability for score in scores),
                maximum_deterioration_probability=max(
                    score.deterioration_probability for score in scores
                ),
                maximum_eligible_regret=regret,
            )
        )

    return tuple(
        sorted(
            summaries,
            key=lambda score: (
                not score.eligible_in_all_scenarios,
                -score.minimum_risk_adjusted_gain,
                -score.minimum_finish_probability,
                score.alternative_id,
            ),
        )
    )


def _policy_assessments(
    cases: tuple[RiskPolicyCase, ...],
    decision: LiveStrategyDecision,
) -> tuple[PolicyAssessment, ...]:
    fingerprint = decision.monte_carlo.fingerprint()

    return tuple(
        PolicyAssessment(
            case,
            rank_live_alternatives(
                decision.monte_carlo,
                decision.driver_id,
                case.policy,
            ),
            fingerprint,
        )
        for case in cases
    )


def evaluate_strategy_sensitivity(
    view: TelemetryView,
    decision: LiveStrategyDecision,
    simulator: MidRaceMonteCarloSimulator,
    *,
    scenario_cases: tuple[ScenarioStressCase, ...] = (),
    policy_cases: tuple[RiskPolicyCase, ...] = (),
    budget: SensitivityBudget | None = None,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    expected_decision_fingerprint: str | None = None,
) -> StrategySensitivityReport:
    """Stress the same alternatives, and separately rescore the reference outcomes."""

    budget = budget or SensitivityBudget()

    workload = _validate_cases(
        decision,
        scenario_cases,
        policy_cases,
        budget,
    )

    verify_live_strategy(
        view,
        decision,
        simulator,
        inference=inference,
        expected_fingerprint=expected_decision_fingerprint,
    )

    assessments = [
        ScenarioAssessment(
            REFERENCE_SCENARIO_ID,
            decision.monte_carlo,
            decision.ranking,
        )
    ]

    for case in scenario_cases:
        runner = _stress_runner(
            simulator,
            case,
        )

        result = runner.run(
            decision.context.checkpoint,
            decision.candidates.alternatives,
        )

        assessments.append(
            _assess(
                case.scenario_id,
                result,
                decision,
            )
        )

    immutable = tuple(assessments)

    return StrategySensitivityReport(
        decision_fingerprint=decision.fingerprint(),
        driver_id=decision.driver_id,
        budget=budget,
        scenario_cases=scenario_cases,
        policy_cases=policy_cases,
        scenario_assessments=immutable,
        robust_ranking=_robust_ranking(
            immutable,
            decision,
        ),
        policy_assessments=_policy_assessments(
            policy_cases,
            decision,
        ),
        reference_recommendation_id=(decision.recommended_alternative_id),
        planned_driver_lap_workload=workload,
    )


def verify_strategy_sensitivity(
    view: TelemetryView,
    decision: LiveStrategyDecision,
    simulator: MidRaceMonteCarloSimulator,
    report: StrategySensitivityReport,
    *,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    workload = _validate_cases(
        decision,
        report.scenario_cases,
        report.policy_cases,
        report.budget,
    )

    verify_live_strategy(
        view,
        decision,
        simulator,
        inference=inference,
    )

    assessments = report.scenario_assessments

    if (
        report.decision_fingerprint != decision.fingerprint()
        or report.driver_id != decision.driver_id
        or report.planned_driver_lap_workload != workload
        or report.reference_recommendation_id != decision.recommended_alternative_id
        or not isinstance(assessments, tuple)
        or len(assessments) != len(report.scenario_cases) + 1
        or assessments[0]
        != ScenarioAssessment(
            REFERENCE_SCENARIO_ID,
            decision.monte_carlo,
            decision.ranking,
        )
    ):
        raise RaceSimulationError("Sensitivity reference or provenance mismatch.")

    for case, assessment in zip(
        report.scenario_cases,
        assessments[1:],
        strict=True,
    ):
        result = assessment.monte_carlo

        if (
            case.scenario_id != assessment.scenario_id
            or result.checkpoint != decision.context.checkpoint
            or result.alternatives != decision.candidates.alternatives
            or result.configuration != decision.monte_carlo.configuration
            or result.engine_fingerprint != decision.monte_carlo.engine_fingerprint
            or result.model_fingerprint != decision.monte_carlo.model_fingerprint
            or result.scenario_configuration != case.configuration
        ):
            raise RaceSimulationError("Stress scenario changed the reference decision basis.")

        _stress_runner(
            simulator,
            case,
        ).verify(result)

        if assessment != _assess(
            case.scenario_id,
            result,
            decision,
        ):
            raise RaceSimulationError("Stress scenario ranking mismatch.")

    if report.robust_ranking != _robust_ranking(
        assessments,
        decision,
    ) or report.policy_assessments != _policy_assessments(
        report.policy_cases,
        decision,
    ):
        raise RaceSimulationError("Sensitivity summaries cannot be reproduced.")

    if expected_fingerprint is not None and report.fingerprint() != expected_fingerprint:
        raise RaceSimulationError("Sensitivity fingerprint mismatch.")
