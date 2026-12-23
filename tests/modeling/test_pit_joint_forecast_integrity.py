"""Verify complete race-horizon coverage in joint uncertainty forecasts."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures

from f1_rsai.modeling.pit_integrated_scenario_optimizer import (
    PitScenarioEnvironment,
)
from f1_rsai.modeling.pit_joint_uncertainty import (
    PitConditionalEnvironment,
    PitJointEnvironmentSet,
)
from f1_rsai.modeling.pit_strategy_robustness import (
    PitRobustScenario,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitScenarioProbability,
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitUncertainLap,
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioFactors,
    PitScenarioSet,
)

DIGEST = "a" * 64


def make_baseline(plan):
    return PitUncertaintyBaseline(
        strategy_fingerprint=plan.fingerprint(),
        forecast_fingerprint=DIGEST,
        source_kind="explicit_components",
        laps=tuple(
            PitUncertainLap(
                race_lap=lap,
                driving_time_seconds=90.0,
                degradation_change_seconds=0.0,
                compound_change_seconds=0.0,
                fuel_change_seconds=0.0,
                track_change_seconds=0.0,
            )
            for lap in range(
                plan.race_state.completed_laps + 1,
                plan.race_state.scheduled_laps + 1,
            )
        ),
    )


def make_environment(provider):
    scenarios = PitScenarioSet(
        (
            PitJointScenario(
                PitScenarioProbability("nominal", 1.0),
                PitScenarioFactors(),
            ),
        )
    )

    parent = PitConditionalEnvironment(
        environment=PitScenarioEnvironment(
            PitRobustScenario("green", 1.0),
            DIGEST,
        ),
        scenario_set=scenarios,
        baseline=provider,
    )

    return PitJointEnvironmentSet((parent,)).joint_environments[0]


def test_complete_horizon():
    plan = race_time_fixtures.make_plan()

    environment = make_environment(make_baseline)

    result = environment.forecast(plan)

    assert result.remaining_time_seconds == pytest.approx(90.0 * plan.race_state.remaining_laps)


def test_truncated_horizon_rejected():
    plan = race_time_fixtures.make_plan()

    def provider(candidate):
        baseline = make_baseline(candidate)

        return replace(
            baseline,
            laps=baseline.laps[:-1],
        )

    environment = make_environment(provider)

    with pytest.raises(
        PitUncertaintyError,
        match="remaining race",
    ):
        environment.forecast(plan)


def test_missing_initial_lap_rejected():
    plan = race_time_fixtures.make_plan()

    def provider(candidate):
        baseline = make_baseline(candidate)

        return replace(
            baseline,
            laps=baseline.laps[1:],
        )

    environment = make_environment(provider)

    with pytest.raises(
        PitUncertaintyError,
        match="remaining race",
    ):
        environment.forecast(plan)


def test_shifted_horizon_rejected():
    plan = race_time_fixtures.make_plan()

    def provider(candidate):
        baseline = make_baseline(candidate)

        return replace(
            baseline,
            laps=tuple(
                replace(
                    lap,
                    race_lap=lap.race_lap + 1,
                )
                for lap in baseline.laps
            ),
        )

    environment = make_environment(provider)

    with pytest.raises(
        PitUncertaintyError,
        match="remaining race",
    ):
        environment.forecast(plan)


def test_extended_horizon_rejected():
    plan = race_time_fixtures.make_plan()

    def provider(candidate):
        baseline = make_baseline(candidate)

        final = replace(
            baseline.laps[-1],
            race_lap=baseline.laps[-1].race_lap + 1,
        )

        return replace(
            baseline,
            laps=baseline.laps + (final,),
        )

    environment = make_environment(provider)

    with pytest.raises(
        PitUncertaintyError,
        match="remaining race",
    ):
        environment.forecast(plan)


def test_strategy_identity_still_enforced():
    plan = race_time_fixtures.make_plan()

    def provider(candidate):
        return replace(
            make_baseline(candidate),
            strategy_fingerprint="f" * 64,
        )

    environment = make_environment(provider)

    with pytest.raises(PitUncertaintyError):
        environment.forecast(plan)


def test_complete_forecast_is_reproducible():
    plan = race_time_fixtures.make_plan()

    environment = make_environment(make_baseline)

    first = environment.forecast(plan)
    second = environment.forecast(plan)

    assert first == second
