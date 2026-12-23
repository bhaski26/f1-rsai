"""Sequential field forecast integration with strategy uncertainty."""

from dataclasses import replace
from math import isclose

from f1_rsai.modeling.pit_conditional_baselines import (
    PitConditionalBaselineProvider,
    validate_baseline,
)
from f1_rsai.modeling.pit_neutralization_contract import (
    PitConditionScenario,
)
from f1_rsai.modeling.pit_neutralization_model import (
    PitNeutralizationForecaster,
)
from f1_rsai.modeling.pit_neutralized_field_integration import (
    PitNeutralizedFieldContext,
    PitNeutralizedFieldForecaster,
    PitNeutralizedFieldResult,
)
from f1_rsai.modeling.pit_neutralized_uncertainty import (
    neutralized_uncertainty_baseline,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitStrategyPlan,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertaintyBaseline,
)

PIT_FIELD_UNCERTAINTY_VERSION = "1.0.0"


def field_uncertainty_baseline(
    result: PitNeutralizedFieldResult,
) -> PitUncertaintyBaseline:
    """Preserve absolute timing while incorporating restart losses."""

    plan = result.forecast.plan

    baseline = neutralized_uncertainty_baseline(result.forecast)

    validate_baseline(
        plan,
        baseline,
    )

    if len(result.transitions) != len(baseline.laps):
        raise PitUncertaintyError("Field transitions do not cover the forecast horizon.")

    laps = []

    for lap, transition in zip(
        baseline.laps,
        result.transitions,
        strict=True,
    ):
        if transition.after.race_lap != lap.race_lap:
            raise PitUncertaintyError("Field transition and baseline lap mismatch.")

        if transition.before.race_lap != lap.race_lap - 1:
            raise PitUncertaintyError("Field transition origin mismatch.")

        restart_loss = transition.restart_loss_seconds

        if restart_loss < 0.0:
            raise PitUncertaintyError("Restart loss cannot be negative.")

        laps.append(
            replace(
                lap,
                driving_time_seconds=(lap.driving_time_seconds + restart_loss),
            )
        )

    combined = PitUncertaintyBaseline(
        strategy_fingerprint=plan.fingerprint(),
        forecast_fingerprint=result.fingerprint(),
        laps=tuple(laps),
        source_kind="explicit_components",
    )

    validate_baseline(
        plan,
        combined,
    )

    if not isclose(
        combined.nominal_time_seconds,
        result.remaining_race_time_seconds,
        rel_tol=1e-12,
        abs_tol=1e-8,
    ):
        raise PitUncertaintyError("Combined field uncertainty time accounting mismatch.")

    return combined


def field_baseline_provider(
    neutralization_forecaster: PitNeutralizationForecaster,
    field_forecaster: PitNeutralizedFieldForecaster,
    scenario: PitConditionScenario,
    context: PitNeutralizedFieldContext,
) -> PitConditionalBaselineProvider:
    """Construct a sequential field conditional forecast provider."""

    def evaluate(
        plan: PitStrategyPlan,
    ) -> PitUncertaintyBaseline:
        if plan.race_state != scenario.race_state:
            raise PitUncertaintyError("Field condition scenario belongs to a stale race state.")

        if context.initial_field.race_lap != plan.race_state.completed_laps:
            raise PitUncertaintyError("Initial field belongs to a stale race boundary.")

        if context.subject_driver_id != plan.race_state.driver_id:
            raise PitUncertaintyError("Field context subject driver mismatch.")

        neutralized = neutralization_forecaster.evaluate(
            plan,
            scenario,
        )

        result = field_forecaster.evaluate(
            neutralized,
            context,
        )

        return field_uncertainty_baseline(result)

    return evaluate
