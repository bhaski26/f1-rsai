"""Verify joint scenarios and uncertainty propagation."""

from dataclasses import replace

import pytest
import test_pit_race_time as race_time_fixtures
from test_pit_race_time import (
    make_evaluator,
    make_plan,
)

from f1_rsai.modeling.pit_uncertainty_contract import (
    PitProbabilityEvidence,
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioProbability,
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_forecast import (
    PitScenarioForecaster,
    PitScenarioLapResult,
    PitUncertainLap,
    PitUncertaintyBaseline,
)
from f1_rsai.modeling.pit_uncertainty_integration import (
    PitUncertaintyEvaluator,
)
from f1_rsai.modeling.pit_uncertainty_scenarios import (
    PitJointScenario,
    PitScenarioAxis,
    PitScenarioFactors,
    PitScenarioGenerator,
    PitScenarioSet,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


@pytest.fixture
def hierarchy(request):
    return request.getfixturevalue("source_hierarchy")


source_hierarchy = race_time_fixtures.hierarchy


def make_scenario(
    identifier="nominal",
    probability=1.0,
    **factors,
):
    return PitJointScenario(
        PitScenarioProbability(
            identifier,
            probability,
        ),
        PitScenarioFactors(**factors),
    )


def make_lap(**changes):
    lap = PitUncertainLap(
        race_lap=21,
        driving_time_seconds=90.0,
        degradation_change_seconds=2.0,
        compound_change_seconds=-1.0,
        fuel_change_seconds=-0.5,
        track_change_seconds=-0.2,
        pit_loss_seconds=20.0,
        lower_pit_loss_seconds=18.0,
        upper_pit_loss_seconds=24.0,
        traffic_loss_seconds=0.5,
    )

    return replace(lap, **changes)


def make_baseline():
    return PitUncertaintyBaseline(
        strategy_fingerprint="a" * 64,
        forecast_fingerprint="b" * 64,
        laps=(
            make_lap(),
            make_lap(
                race_lap=22,
                pit_loss_seconds=0.0,
                lower_pit_loss_seconds=0.0,
                upper_pit_loss_seconds=0.0,
            ),
        ),
        source_kind="explicit_components",
    )


def make_scenario_set():
    return PitScenarioSet(
        scenarios=(
            make_scenario(
                "nominal",
                0.5,
            ),
            make_scenario(
                "favourable",
                0.25,
                degradation_multiplier=0.5,
                pit_loss_position=-1.0,
                traffic_multiplier=0.0,
            ),
            make_scenario(
                "adverse",
                0.25,
                degradation_multiplier=1.5,
                pit_loss_position=1.0,
                traffic_multiplier=2.0,
            ),
        ),
        evidence=PitProbabilityEvidence.SYNTHETIC,
    )


def make_axes():
    return (
        PitScenarioAxis(
            "pace",
            (
                make_scenario(
                    "fast",
                    0.4,
                    degradation_multiplier=0.8,
                ),
                make_scenario(
                    "slow",
                    0.6,
                    degradation_multiplier=1.2,
                ),
            ),
        ),
        PitScenarioAxis(
            "pit",
            (
                make_scenario(
                    "short",
                    0.25,
                    pit_loss_position=-1.0,
                ),
                make_scenario(
                    "normal",
                    0.5,
                ),
                make_scenario(
                    "long",
                    0.25,
                    pit_loss_position=1.0,
                ),
            ),
        ),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("degradation_multiplier", -1.0),
        ("compound_offset_multiplier", -1.0),
        ("fuel_multiplier", -1.0),
        ("track_evolution_multiplier", -1.0),
        ("traffic_multiplier", -1.0),
        ("degradation_multiplier", 11.0),
        ("pit_loss_position", -1.1),
        ("pit_loss_position", 1.1),
        ("additional_lap_seconds", -31.0),
        ("additional_lap_seconds", 31.0),
        ("traffic_multiplier", float("nan")),
        ("fuel_multiplier", float("inf")),
    ],
)
def test_invalid_factors(field, value):
    with pytest.raises(TyreDegradationError):
        PitScenarioFactors(**{field: value})


def test_nominal_factor_identity():
    factors = PitScenarioFactors(
        degradation_multiplier=1.2,
        pit_loss_position=0.5,
    )

    assert factors.combine(PitScenarioFactors()) == factors


def test_factor_composition():
    first = PitScenarioFactors(
        degradation_multiplier=2.0,
        additional_lap_seconds=0.5,
        pit_loss_position=0.2,
    )

    second = PitScenarioFactors(
        degradation_multiplier=0.5,
        additional_lap_seconds=0.7,
        pit_loss_position=0.3,
    )

    combined = first.combine(second)

    assert combined.degradation_multiplier == 1.0
    assert combined.additional_lap_seconds == pytest.approx(1.2)
    assert combined.pit_loss_position == pytest.approx(0.5)


def test_invalid_combined_pit_position():
    first = PitScenarioFactors(pit_loss_position=0.8)

    with pytest.raises(TyreDegradationError):
        first.combine(PitScenarioFactors(pit_loss_position=0.5))


def test_empty_scenario_set():
    with pytest.raises(PitUncertaintyError):
        PitScenarioSet(())


def test_duplicate_scenarios():
    with pytest.raises(PitUncertaintyError):
        PitScenarioSet(
            (
                make_scenario("same", 0.5),
                make_scenario("same", 0.5),
            )
        )


def test_invalid_scenario_probability_sum():
    with pytest.raises(PitUncertaintyError):
        PitScenarioSet(
            (
                make_scenario("first", 0.4),
                make_scenario("second", 0.4),
            )
        )


def test_scenario_lookup():
    scenario_set = make_scenario_set()

    assert scenario_set.scenario_for("adverse").factors.degradation_multiplier == 1.5


def test_unknown_scenario():
    with pytest.raises(PitUncertaintyError):
        make_scenario_set().scenario_for("missing")


def test_scenario_set_fingerprint_order():
    first = make_scenario_set()

    second = replace(
        first,
        scenarios=tuple(reversed(first.scenarios)),
    )

    assert first.fingerprint() == second.fingerprint()


def test_cartesian_generation():
    result = PitScenarioGenerator().generate(make_axes())

    assert len(result.scenarios) == 6
    assert result.distribution.total_probability == pytest.approx(1.0)

    assert result.distribution.probability_for("pace=fast|pit=short") == pytest.approx(0.1)

    assert result.distribution.probability_for("pace=slow|pit=normal") == pytest.approx(0.3)


def test_cartesian_factors():
    result = PitScenarioGenerator().generate(make_axes())

    scenario = result.scenario_for("pace=slow|pit=long")

    assert scenario.factors.degradation_multiplier == 1.2
    assert scenario.factors.pit_loss_position == 1.0


def test_cartesian_marginal_probability():
    result = PitScenarioGenerator().generate(make_axes())

    fast_probability = sum(
        scenario.probability.probability
        for scenario in result.scenarios
        if scenario.scenario_id.startswith("pace=fast|")
    )

    assert fast_probability == pytest.approx(0.4)


def test_scenario_budget():
    with pytest.raises(PitUncertaintyError):
        PitScenarioGenerator(maximum_scenarios=5).generate(make_axes())


def test_exact_scenario_budget():
    result = PitScenarioGenerator(maximum_scenarios=6).generate(make_axes())

    assert len(result.scenarios) == 6


def test_duplicate_axis():
    axis = make_axes()[0]

    with pytest.raises(PitUncertaintyError):
        PitScenarioGenerator().generate((axis, axis))


def test_empty_axis():
    with pytest.raises(PitUncertaintyError):
        PitScenarioAxis(
            "empty",
            (),
        )


@pytest.mark.parametrize(
    "identifier",
    ["a|b", "a=b"],
)
def test_axis_separator_rejected(identifier):
    with pytest.raises(PitUncertaintyError):
        PitScenarioAxis(
            identifier,
            (make_scenario(),),
        )


@pytest.mark.parametrize(
    "identifier",
    ["a|b", "a=b"],
)
def test_alternative_separator_rejected(identifier):
    with pytest.raises(PitUncertaintyError):
        PitScenarioAxis(
            "axis",
            (make_scenario(identifier),),
        )


def test_nominal_generation():
    result = PitScenarioGenerator().generate(())

    assert len(result.scenarios) == 1
    assert result.scenarios[0].scenario_id == "nominal"
    assert result.scenarios[0].factors == PitScenarioFactors()


def test_generation_order_independent():
    axes = make_axes()

    first = PitScenarioGenerator().generate(axes)

    second = PitScenarioGenerator().generate(tuple(reversed(axes)))

    assert first.fingerprint() == second.fingerprint()


def test_alternative_order_independent():
    axes = make_axes()

    reordered = tuple(
        replace(
            axis,
            alternatives=tuple(reversed(axis.alternatives)),
        )
        for axis in axes
    )

    first = PitScenarioGenerator().generate(axes)
    second = PitScenarioGenerator().generate(reordered)

    assert first.fingerprint() == second.fingerprint()


def test_joint_correlated_factors_preserved():
    result = make_scenario_set()

    adverse = result.scenario_for("adverse")

    assert adverse.factors.degradation_multiplier == 1.5
    assert adverse.factors.traffic_multiplier == 2.0
    assert adverse.factors.pit_loss_position == 1.0


def test_nominal_lap_accounting():
    lap = make_lap()

    result = PitScenarioLapResult(
        lap,
        PitScenarioFactors(),
    )

    assert result.driving_time_seconds == 90.0
    assert result.pit_loss_seconds == 20.0
    assert result.traffic_loss_seconds == 0.5
    assert result.total_time_seconds == 110.5
    assert result.adjustment_seconds == 0.0


@pytest.mark.parametrize(
    ("position", "expected"),
    [
        (-1.0, 18.0),
        (-0.5, 19.0),
        (0.0, 20.0),
        (0.5, 22.0),
        (1.0, 24.0),
    ],
)
def test_asymmetric_pit_loss(position, expected):
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(pit_loss_position=position),
    )

    assert result.pit_loss_seconds == expected


def test_signed_negative_pit_loss():
    result = PitScenarioLapResult(
        make_lap(
            pit_loss_seconds=-2.0,
            lower_pit_loss_seconds=-4.0,
            upper_pit_loss_seconds=1.0,
        ),
        PitScenarioFactors(pit_loss_position=-1.0),
    )

    assert result.pit_loss_seconds == -4.0
    assert result.total_time_seconds == pytest.approx(86.5)


def test_degradation_adjustment():
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(degradation_multiplier=1.5),
    )

    assert result.driving_time_seconds == 91.0


def test_negative_degradation_adjustment():
    result = PitScenarioLapResult(
        make_lap(degradation_change_seconds=-2.0),
        PitScenarioFactors(degradation_multiplier=1.5),
    )

    assert result.driving_time_seconds == 89.0


def test_compound_adjustment():
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(compound_offset_multiplier=2.0),
    )

    assert result.driving_time_seconds == 89.0


def test_signed_fuel_adjustment():
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(fuel_multiplier=2.0),
    )

    assert result.driving_time_seconds == 89.5


def test_track_adjustment():
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(track_evolution_multiplier=2.0),
    )

    assert result.driving_time_seconds == pytest.approx(89.8)


def test_traffic_adjustment():
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(traffic_multiplier=2.0),
    )

    assert result.traffic_loss_seconds == 1.0
    assert result.adjustment_seconds == 0.5


def test_additional_lap_adjustment():
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(additional_lap_seconds=1.5),
    )

    assert result.driving_time_seconds == 91.5


def test_combined_adjustments():
    result = PitScenarioLapResult(
        make_lap(),
        PitScenarioFactors(
            degradation_multiplier=1.5,
            compound_offset_multiplier=2.0,
            fuel_multiplier=2.0,
            track_evolution_multiplier=2.0,
            pit_loss_position=0.5,
            traffic_multiplier=2.0,
            additional_lap_seconds=1.0,
        ),
    )

    assert result.driving_time_seconds == pytest.approx(90.3)
    assert result.pit_loss_seconds == 22.0
    assert result.traffic_loss_seconds == 1.0
    assert result.total_time_seconds == pytest.approx(113.3)


def test_invalid_pit_bounds():
    with pytest.raises(PitUncertaintyError):
        make_lap(lower_pit_loss_seconds=21.0)


def test_negative_traffic_loss():
    with pytest.raises(PitUncertaintyError):
        make_lap(traffic_loss_seconds=-1.0)


def test_nonpositive_scenario_driving_time():
    with pytest.raises(PitUncertaintyError):
        PitScenarioLapResult(
            make_lap(driving_time_seconds=10.0),
            PitScenarioFactors(additional_lap_seconds=-20.0),
        )


def test_nonconsecutive_baseline():
    baseline = make_baseline()

    with pytest.raises(PitUncertaintyError):
        replace(
            baseline,
            laps=(
                baseline.laps[0],
                replace(
                    baseline.laps[1],
                    race_lap=24,
                ),
            ),
        )


def test_nominal_forecast_identity():
    baseline = make_baseline()

    result = PitScenarioForecaster().evaluate(
        baseline,
        make_scenario(),
    )

    assert baseline.nominal_time_seconds == 201.0
    assert result.remaining_time_seconds == 201.0
    assert result.adjustment_seconds == 0.0


def test_forecast_accounting():
    baseline = make_baseline()

    result = PitScenarioForecaster().evaluate(
        baseline,
        make_scenario(
            degradation_multiplier=1.5,
            traffic_multiplier=2.0,
            pit_loss_position=1.0,
        ),
    )

    assert result.driving_time_seconds == 182.0
    assert result.pit_loss_seconds == 24.0
    assert result.traffic_loss_seconds == 2.0
    assert result.remaining_time_seconds == 208.0


def test_forecast_tampering_rejected():
    result = PitScenarioForecaster().evaluate(
        make_baseline(),
        make_scenario(),
    )

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            laps=result.laps[:-1],
        )


def test_forecast_factor_tampering_rejected():
    result = PitScenarioForecaster().evaluate(
        make_baseline(),
        make_scenario(),
    )

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            scenario=make_scenario(degradation_multiplier=2.0),
        )


def test_complete_uncertainty_evaluation():
    result = PitUncertaintyEvaluator().evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    assert len(result.forecasts) == 3

    assert result.forecast_for("nominal").remaining_time_seconds == 201.0

    assert result.forecast_for("favourable").remaining_time_seconds == 196.0

    assert result.forecast_for("adverse").remaining_time_seconds == 208.0

    assert result.risk.expected_time_seconds == pytest.approx(201.5)


def test_uncertainty_adjustments():
    result = PitUncertaintyEvaluator().evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    assert result.expected_adjustment_seconds == pytest.approx(0.5)
    assert result.worst_adjustment_seconds == 7.0
    assert result.best_adjustment_seconds == -5.0


def test_uncertainty_cvar():
    result = PitUncertaintyEvaluator(
        PitRiskConfig(
            objective=PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
            confidence_level=0.9,
        )
    ).evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    assert result.risk.risk_score_seconds == pytest.approx(208.0)


def test_missing_scenario_forecast():
    result = PitUncertaintyEvaluator().evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            forecasts=result.forecasts[:-1],
        )


def test_duplicate_scenario_forecast():
    result = PitUncertaintyEvaluator().evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            forecasts=(
                *result.forecasts,
                result.forecasts[0],
            ),
        )


def test_mismatched_forecast_baseline():
    result = PitUncertaintyEvaluator().evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            baseline=replace(
                result.baseline,
                strategy_fingerprint="c" * 64,
            ),
        )


def test_uncertainty_fingerprint_deterministic():
    evaluator = PitUncertaintyEvaluator()

    first = evaluator.evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    second = evaluator.evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    assert first.fingerprint() == second.fingerprint()


def test_uncertainty_forecast_order_independent():
    result = PitUncertaintyEvaluator().evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    reordered = replace(
        result,
        forecasts=tuple(reversed(result.forecasts)),
    )

    assert result.fingerprint() == reordered.fingerprint()


def test_finished_race():
    baseline = replace(
        make_baseline(),
        laps=(),
    )

    result = PitUncertaintyEvaluator().evaluate(
        baseline,
        make_scenario_set(),
    )

    assert result.risk.expected_time_seconds == 0.0
    assert result.risk.standard_deviation_seconds == 0.0


def test_real_race_time_adapter(hierarchy):
    forecast = make_evaluator(hierarchy).evaluate(make_plan())

    baseline = PitUncertaintyBaseline.from_race_time(forecast)

    assert baseline.strategy_fingerprint == forecast.plan.fingerprint()

    assert baseline.nominal_time_seconds == pytest.approx(forecast.remaining_race_time_seconds)

    assert len(baseline.laps) == len(forecast.laps)


def test_real_race_time_nominal_scenario(hierarchy):
    forecast = make_evaluator(hierarchy).evaluate(make_plan())

    baseline = PitUncertaintyBaseline.from_race_time(forecast)

    result = PitUncertaintyEvaluator().evaluate(
        baseline,
        PitScenarioGenerator().generate(()),
    )

    assert result.risk.expected_time_seconds == pytest.approx(forecast.remaining_race_time_seconds)

    assert result.risk.standard_deviation_seconds == 0.0


def test_real_race_time_scenario_perturbation(hierarchy):
    forecast = make_evaluator(hierarchy).evaluate(make_plan())

    baseline = PitUncertaintyBaseline.from_race_time(forecast)

    scenario_set = PitScenarioSet(
        (
            make_scenario(
                "nominal",
                0.5,
            ),
            make_scenario(
                "slower",
                0.5,
                additional_lap_seconds=1.0,
            ),
        )
    )

    result = PitUncertaintyEvaluator().evaluate(
        baseline,
        scenario_set,
    )

    assert result.expected_adjustment_seconds == pytest.approx(len(forecast.laps) * 0.5)


def test_evidence_boundaries():
    result = PitUncertaintyEvaluator().evaluate(
        make_baseline(),
        make_scenario_set(),
    )

    assert not result.deployment_authorized
    assert result.payload()["probabilities_calibrated"] is False

    assert result.payload()["predictive_coverage_validated"] is False

    assert result.forecasts[0].payload()["traffic_dynamically_recomputed"] is False
