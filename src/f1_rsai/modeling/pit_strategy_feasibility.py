"""Deterministic feasibility evaluation of future pit-stop plans."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_strategy_constraints import (
    PitConstraintCode,
    PitConstraintError,
    PitStrategyConstraints,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
)
from f1_rsai.modeling.pit_strategy_stints import (
    build_strategy_stints,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_integer,
)


@dataclass(frozen=True, slots=True)
class PitConstraintViolation:
    """One structured strategy feasibility violation."""

    code: PitConstraintCode
    message: str
    race_lap: int | None = None
    tyre_set_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.code, PitConstraintCode):
            raise PitConstraintError("Invalid constraint code.")

        if not isinstance(self.message, str) or not self.message.strip():
            raise PitConstraintError("Violation message cannot be empty.")

        if self.race_lap is not None:
            validate_integer(
                "race_lap",
                self.race_lap,
                minimum=1,
            )

        if self.tyre_set_id is not None and (
            not isinstance(self.tyre_set_id, str) or not self.tyre_set_id.strip()
        ):
            raise PitConstraintError("Invalid violation tyre identifier.")

    def payload(self) -> dict[str, object]:
        return {
            "code": self.code.value,
            "message": self.message,
            "race_lap": self.race_lap,
            "tyre_set_id": self.tyre_set_id,
        }


def evaluate_violations(
    plan: PitStrategyPlan,
    constraints: PitStrategyConstraints,
) -> tuple[PitConstraintViolation, ...]:
    """Evaluate all configured constraints without short-circuiting."""

    if not isinstance(plan, PitStrategyPlan):
        raise PitConstraintError("Invalid strategy plan.")

    if not isinstance(constraints, PitStrategyConstraints):
        raise PitConstraintError("Invalid strategy constraints.")

    violations: list[PitConstraintViolation] = []

    if len(plan.final_compounds) < constraints.minimum_distinct_compounds:
        violations.append(
            PitConstraintViolation(
                PitConstraintCode.MINIMUM_COMPOUNDS,
                "Insufficient distinct compounds.",
            )
        )

    for compound in sorted(
        constraints.required_compounds,
        key=lambda item: item.value,
    ):
        if compound not in plan.final_compounds:
            violations.append(
                PitConstraintViolation(
                    PitConstraintCode.REQUIRED_COMPOUND,
                    f"Required compound missing: {compound.value}",
                )
            )

    if plan.total_pit_stops < constraints.minimum_total_stops:
        violations.append(
            PitConstraintViolation(
                PitConstraintCode.MINIMUM_STOPS,
                "Insufficient total pit stops.",
            )
        )

    if plan.total_pit_stops > constraints.maximum_total_stops:
        violations.append(
            PitConstraintViolation(
                PitConstraintCode.MAXIMUM_STOPS,
                "Maximum total pit stops exceeded.",
            )
        )

    for stop in plan.stops:
        if stop.pit_lap in constraints.prohibited_pit_laps:
            violations.append(
                PitConstraintViolation(
                    PitConstraintCode.PROHIBITED_PIT_LAP,
                    "Pit stop occurs on a prohibited lap.",
                    race_lap=stop.pit_lap,
                    tyre_set_id=stop.tyre_set_id,
                )
            )

        if constraints.permitted_pit_windows and not any(
            window.contains(stop.pit_lap) for window in constraints.permitted_pit_windows
        ):
            violations.append(
                PitConstraintViolation(
                    PitConstraintCode.PIT_WINDOW,
                    "Pit stop occurs outside permitted windows.",
                    race_lap=stop.pit_lap,
                    tyre_set_id=stop.tyre_set_id,
                )
            )

    stints = build_strategy_stints(plan)

    for index, stint in enumerate(stints):
        initial_exempt = index == 0 and constraints.exempt_initial_stint

        final_exempt = index == len(stints) - 1 and constraints.exempt_final_stint

        if (
            not initial_exempt
            and not final_exempt
            and stint.lap_count < constraints.minimum_future_stint_laps
        ):
            violations.append(
                PitConstraintViolation(
                    PitConstraintCode.MINIMUM_STINT_LENGTH,
                    "Future stint is shorter than configured minimum.",
                    race_lap=stint.start_lap,
                    tyre_set_id=stint.tyre.set_id,
                )
            )

        maximum_age = constraints.maximum_age_for(stint.tyre.compound)

        if maximum_age is not None and stint.final_tyre_age > maximum_age:
            first_invalid_lap = stint.start_lap + max(0, maximum_age - stint.tyre.age_laps)

            violations.append(
                PitConstraintViolation(
                    PitConstraintCode.MAXIMUM_TYRE_AGE,
                    "Configured maximum tyre age exceeded.",
                    race_lap=first_invalid_lap,
                    tyre_set_id=stint.tyre.set_id,
                )
            )

    return tuple(violations)


@dataclass(frozen=True, slots=True)
class PitStrategyFeasibility:
    """Reproducible strategy constraint evaluation result."""

    plan: PitStrategyPlan
    constraints: PitStrategyConstraints
    violations: tuple[PitConstraintViolation, ...]

    def __post_init__(self) -> None:
        expected = evaluate_violations(
            self.plan,
            self.constraints,
        )

        if self.violations != expected:
            raise PitConstraintError("Feasibility violations do not match strategy.")

    @property
    def feasible(self) -> bool:
        return not self.violations

    @property
    def violation_count(self) -> int:
        return len(self.violations)

    @property
    def violation_codes(self) -> tuple[PitConstraintCode, ...]:
        return tuple(
            sorted(
                {violation.code for violation in self.violations},
                key=lambda item: item.value,
            )
        )

    @property
    def deployment_authorized(self) -> bool:
        return False

    def require_feasible(self) -> None:
        if not self.feasible:
            codes = ", ".join(code.value for code in self.violation_codes)

            raise PitConstraintError(f"Strategy is infeasible: {codes}")

    def payload(self) -> dict[str, object]:
        return {
            "plan_fingerprint": self.plan.fingerprint(),
            "constraints_fingerprint": self.constraints.fingerprint(),
            "feasible": self.feasible,
            "violation_count": self.violation_count,
            "violations": [violation.payload() for violation in self.violations],
            "regulatory_compliance_certified": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitStrategyFeasibilityEvaluator:
    """Evaluate plans against explicitly configured constraints."""

    def __init__(
        self,
        constraints: PitStrategyConstraints | None = None,
    ) -> None:
        self.constraints = constraints if constraints is not None else PitStrategyConstraints()

        if not isinstance(self.constraints, PitStrategyConstraints):
            raise PitConstraintError("Invalid strategy constraints.")

    def evaluate(
        self,
        plan: PitStrategyPlan,
    ) -> PitStrategyFeasibility:
        return PitStrategyFeasibility(
            plan=plan,
            constraints=self.constraints,
            violations=evaluate_violations(
                plan,
                self.constraints,
            ),
        )

    def evaluate_many(
        self,
        plans: tuple[PitStrategyPlan, ...],
    ) -> tuple[PitStrategyFeasibility, ...]:
        if not isinstance(plans, tuple):
            raise PitConstraintError("Strategy plans must be a tuple.")

        return tuple(self.evaluate(plan) for plan in plans)

    def feasible_plans(
        self,
        plans: tuple[PitStrategyPlan, ...],
    ) -> tuple[PitStrategyPlan, ...]:
        return tuple(result.plan for result in self.evaluate_many(plans) if result.feasible)
