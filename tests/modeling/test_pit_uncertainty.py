"""Verify probability contracts, risk mathematics and paired comparisons."""

from dataclasses import replace
from math import sqrt

import pytest

from f1_rsai.modeling.pit_risk_comparison import (
    PitPairedRiskComparison,
)
from f1_rsai.modeling.pit_uncertainty_contract import (
    PitProbabilityEvidence,
    PitRiskConfig,
    PitRiskObjective,
    PitScenarioDistribution,
    PitScenarioProbability,
    PitUncertaintyError,
)
from f1_rsai.modeling.pit_uncertainty_model import (
    PitScenarioTime,
    PitStrategyRiskModel,
    PitStrategyTimeDistribution,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)


def make_distribution():
    return PitScenarioDistribution(
        scenarios=(
            PitScenarioProbability("green", 0.5),
            PitScenarioProbability("vsc", 0.3),
            PitScenarioProbability("sc", 0.2),
        ),
        evidence=PitProbabilityEvidence.SYNTHETIC,
    )


def make_times(
    times=(100.0, 110.0, 140.0),
    *,
    strategy="a",
    distribution=None,
):
    return PitStrategyTimeDistribution(
        strategy_fingerprint=strategy * 64,
        distribution=(distribution if distribution is not None else make_distribution()),
        outcomes=tuple(
            PitScenarioTime(
                scenario_id,
                time,
                str(index + 1) * 64,
            )
            for index, (scenario_id, time) in enumerate(
                zip(
                    ("green", "vsc", "sc"),
                    times,
                    strict=True,
                )
            )
        ),
    )


@pytest.mark.parametrize(
    "probability",
    [
        -0.1,
        0.0,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_probability(probability):
    with pytest.raises(TyreDegradationError):
        PitScenarioProbability(
            "green",
            probability,
        )


def test_single_probability_one():
    result = PitScenarioProbability(
        "green",
        1.0,
    )

    assert result.probability == 1.0


@pytest.mark.parametrize(
    "identifier",
    ["", " ", " green", "green "],
)
def test_invalid_scenario_identifier(identifier):
    with pytest.raises(TyreDegradationError):
        PitScenarioProbability(
            identifier,
            0.5,
        )


def test_empty_distribution():
    with pytest.raises(PitUncertaintyError):
        PitScenarioDistribution(())


def test_duplicate_scenario():
    with pytest.raises(PitUncertaintyError):
        PitScenarioDistribution(
            (
                PitScenarioProbability("green", 0.5),
                PitScenarioProbability("green", 0.5),
            )
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        (0.4, 0.4),
        (0.6, 0.6),
        (0.1, 0.2),
    ],
)
def test_invalid_probability_sum(probabilities):
    with pytest.raises(PitUncertaintyError):
        PitScenarioDistribution(
            tuple(
                PitScenarioProbability(
                    f"scenario_{index}",
                    probability,
                )
                for index, probability in enumerate(probabilities)
            )
        )


def test_probability_lookup():
    distribution = make_distribution()

    assert distribution.probability_for("green") == pytest.approx(0.5)

    assert distribution.total_probability == pytest.approx(1.0)


def test_unknown_scenario():
    with pytest.raises(PitUncertaintyError):
        make_distribution().probability_for("unknown")


def test_distribution_order_independent_fingerprint():
    first = make_distribution()

    second = replace(
        first,
        scenarios=tuple(reversed(first.scenarios)),
    )

    assert first.fingerprint() == second.fingerprint()


@pytest.mark.parametrize(
    "confidence",
    [
        -0.1,
        0.0,
        1.0,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_confidence(confidence):
    with pytest.raises(TyreDegradationError):
        PitRiskConfig(confidence_level=confidence)


@pytest.mark.parametrize(
    "aversion",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_risk_aversion(aversion):
    with pytest.raises(TyreDegradationError):
        PitRiskConfig(risk_aversion=aversion)


def test_mean_cvar_aversion_upper_bound():
    with pytest.raises(PitUncertaintyError):
        PitRiskConfig(
            objective=PitRiskObjective.MEAN_CVAR,
            risk_aversion=1.1,
        )


@pytest.mark.parametrize(
    "time",
    [
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_scenario_time(time):
    with pytest.raises(TyreDegradationError):
        PitScenarioTime(
            "green",
            time,
            "a" * 64,
        )


def test_zero_remaining_time():
    outcome = PitScenarioTime(
        "green",
        0.0,
        "a" * 64,
    )

    assert outcome.remaining_time_seconds == 0.0


def test_invalid_forecast_digest():
    with pytest.raises(TyreDegradationError):
        PitScenarioTime(
            "green",
            100.0,
            "invalid",
        )


def test_missing_scenario_outcome():
    result = make_times()

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            outcomes=result.outcomes[:-1],
        )


def test_duplicate_scenario_outcome():
    result = make_times()

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            outcomes=(
                *result.outcomes,
                result.outcomes[0],
            ),
        )


def test_unknown_scenario_outcome():
    result = make_times()

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            outcomes=(
                *result.outcomes[:-1],
                replace(
                    result.outcomes[-1],
                    scenario_id="unknown",
                ),
            ),
        )


def test_expected_time():
    assert make_times().expected_time_seconds == pytest.approx(111.0)


def test_variance():
    assert make_times().variance_seconds_squared == pytest.approx(229.0)


def test_standard_deviation():
    assert make_times().standard_deviation_seconds == pytest.approx(sqrt(229.0))


def test_best_worst_and_range():
    result = make_times()

    assert result.best_case_seconds == 100.0
    assert result.worst_case_seconds == 140.0
    assert result.range_seconds == 40.0


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, 100.0),
        (0.1, 100.0),
        (0.5, 100.0),
        (0.5001, 110.0),
        (0.8, 110.0),
        (0.8001, 140.0),
        (0.95, 140.0),
        (1.0, 140.0),
    ],
)
def test_weighted_quantiles(probability, expected):
    assert make_times().quantile(probability) == expected


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_quantile(probability):
    with pytest.raises(TyreDegradationError):
        make_times().quantile(probability)


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [
        (0.5, 122.0),
        (0.6, 125.0),
        (0.7, 130.0),
        (0.75, 134.0),
        (0.8, 140.0),
        (0.9, 140.0),
        (0.95, 140.0),
        (0.99, 140.0),
    ],
)
def test_exact_weighted_cvar(confidence, expected):
    assert make_times().conditional_value_at_risk(confidence) == pytest.approx(expected)


@pytest.mark.parametrize(
    "confidence",
    [0.0, 1.0, -0.1, 1.1, float("nan")],
)
def test_invalid_cvar_confidence(confidence):
    with pytest.raises(TyreDegradationError):
        make_times().conditional_value_at_risk(confidence)


def test_cvar_fractional_boundary_probability():
    result = make_times()

    assert result.conditional_value_at_risk(0.75) == pytest.approx(
        (140.0 * 0.2 + 110.0 * 0.05) / 0.25
    )


def test_constant_distribution():
    result = make_times((100.0, 100.0, 100.0))

    assert result.expected_time_seconds == pytest.approx(100.0)

    assert result.variance_seconds_squared == pytest.approx(0.0)

    assert result.standard_deviation_seconds == pytest.approx(0.0)

    assert result.conditional_value_at_risk(0.95) == pytest.approx(100.0)


def test_single_scenario_distribution():
    result = PitStrategyTimeDistribution(
        strategy_fingerprint="a" * 64,
        distribution=PitScenarioDistribution(
            (
                PitScenarioProbability(
                    "green",
                    1.0,
                ),
            )
        ),
        outcomes=(
            PitScenarioTime(
                "green",
                100.0,
                "b" * 64,
            ),
        ),
    )

    assert result.expected_time_seconds == 100.0
    assert result.variance_seconds_squared == 0.0

    assert result.conditional_value_at_risk(0.99) == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (99.0, 1.0),
        (100.0, 0.5),
        (110.0, 0.2),
        (139.0, 0.2),
        (140.0, 0.0),
        (150.0, 0.0),
    ],
)
def test_target_exceedance(target, expected):
    result = make_times()

    assert result.probability_exceeding(target) == pytest.approx(expected)

    assert result.probability_at_or_below(target) == pytest.approx(1.0 - expected)


def test_expected_excess():
    assert make_times().expected_excess_seconds(110.0) == pytest.approx(6.0)


def test_downside_deviation():
    assert make_times().downside_deviation_seconds == pytest.approx(sqrt(0.2 * 29.0**2))


@pytest.mark.parametrize(
    ("objective", "aversion", "expected"),
    [
        (
            PitRiskObjective.EXPECTED_TIME,
            1.0,
            111.0,
        ),
        (
            PitRiskObjective.WORST_CASE,
            1.0,
            140.0,
        ),
        (
            PitRiskObjective.MEAN_STANDARD_DEVIATION,
            2.0,
            111.0 + 2.0 * sqrt(229.0),
        ),
        (
            PitRiskObjective.VALUE_AT_RISK,
            1.0,
            110.0,
        ),
        (
            PitRiskObjective.CONDITIONAL_VALUE_AT_RISK,
            1.0,
            130.0,
        ),
        (
            PitRiskObjective.MEAN_CVAR,
            0.5,
            120.5,
        ),
        (
            PitRiskObjective.MEAN_CVAR,
            0.0,
            111.0,
        ),
        (
            PitRiskObjective.MEAN_CVAR,
            1.0,
            130.0,
        ),
    ],
)
def test_risk_objectives(objective, aversion, expected):
    result = PitStrategyRiskModel(
        PitRiskConfig(
            objective=objective,
            confidence_level=0.7,
            risk_aversion=aversion,
        )
    ).evaluate(make_times())

    assert result.risk_score_seconds == pytest.approx(expected)


def test_target_risk_result():
    result = PitStrategyRiskModel(PitRiskConfig(target_time_seconds=110.0)).evaluate(make_times())

    assert result.target_exceedance_probability == pytest.approx(0.2)

    assert result.target_expected_excess_seconds == pytest.approx(6.0)


def test_unspecified_target():
    result = PitStrategyRiskModel().evaluate(make_times())

    assert result.target_exceedance_probability is None
    assert result.target_expected_excess_seconds is None


def test_risk_aversion_changes_strategy_preference():
    aggressive = make_times(
        (90.0, 100.0, 160.0),
        strategy="a",
    )

    conservative = make_times(
        (110.0, 110.0, 110.0),
        strategy="b",
    )

    expected_model = PitStrategyRiskModel()

    risk_model = PitStrategyRiskModel(
        PitRiskConfig(
            objective=(PitRiskObjective.CONDITIONAL_VALUE_AT_RISK),
            confidence_level=0.9,
        )
    )

    assert (
        expected_model.evaluate(aggressive).risk_score_seconds
        < expected_model.evaluate(conservative).risk_score_seconds
    )

    assert (
        risk_model.evaluate(aggressive).risk_score_seconds
        > risk_model.evaluate(conservative).risk_score_seconds
    )


def test_cvar_monotonicity():
    result = make_times()

    values = [
        result.conditional_value_at_risk(confidence)
        for confidence in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99)
    ]

    assert values == sorted(values)


def test_cvar_not_below_var():
    result = make_times()

    for confidence in (
        0.1,
        0.5,
        0.7,
        0.9,
        0.99,
    ):
        assert result.conditional_value_at_risk(confidence) >= result.quantile(confidence) - 1e-10


def test_translation_invariance():
    original = make_times()

    shifted = make_times((120.0, 130.0, 160.0))

    assert shifted.expected_time_seconds == pytest.approx(original.expected_time_seconds + 20.0)

    assert shifted.variance_seconds_squared == pytest.approx(original.variance_seconds_squared)

    assert shifted.conditional_value_at_risk(0.7) == pytest.approx(
        original.conditional_value_at_risk(0.7) + 20.0
    )


def test_outcome_order_independent_fingerprint():
    original = make_times()

    reordered = replace(
        original,
        outcomes=tuple(reversed(original.outcomes)),
    )

    assert original.fingerprint() == reordered.fingerprint()


def make_comparison(
    alternative_times=(95.0, 110.0, 150.0),
    *,
    tolerance=0.1,
):
    model = PitStrategyRiskModel()

    return PitPairedRiskComparison(
        baseline=model.evaluate(make_times()),
        alternative=model.evaluate(
            make_times(
                alternative_times,
                strategy="b",
            )
        ),
        tolerance_seconds=tolerance,
    )


def test_paired_expected_advantage():
    assert make_comparison().expected_advantage_seconds == pytest.approx(0.5)


def test_paired_win_probabilities():
    result = make_comparison()

    assert result.alternative_win_probability == pytest.approx(0.5)

    assert result.baseline_win_probability == pytest.approx(0.2)

    assert result.tie_probability == pytest.approx(0.3)


def test_paired_probability_conservation():
    result = make_comparison()

    assert (
        result.alternative_win_probability
        + result.baseline_win_probability
        + result.tie_probability
    ) == pytest.approx(1.0)


def test_paired_regret():
    result = make_comparison()

    assert result.expected_alternative_regret_seconds == pytest.approx(2.0)

    assert result.expected_baseline_regret_seconds == pytest.approx(2.5)


def test_paired_advantage_extremes():
    result = make_comparison()

    assert result.best_alternative_advantage_seconds == 5.0
    assert result.worst_alternative_advantage_seconds == -10.0


def test_risk_score_advantage():
    result = make_comparison()

    assert result.risk_score_advantage_seconds == pytest.approx(0.5)


def test_paired_comparison_antisymmetry():
    first = make_comparison()

    second = PitPairedRiskComparison(
        baseline=first.alternative,
        alternative=first.baseline,
    )

    assert first.expected_advantage_seconds == pytest.approx(-second.expected_advantage_seconds)

    assert first.alternative_win_probability == pytest.approx(second.baseline_win_probability)


def test_paired_tolerance():
    result = make_comparison(tolerance=10.0)

    assert result.tie_probability == pytest.approx(1.0)

    assert result.alternative_win_probability == 0.0
    assert result.baseline_win_probability == 0.0


def test_alternative_dominance():
    result = make_comparison((95.0, 110.0, 130.0))

    assert result.alternative_weakly_dominates
    assert not result.baseline_weakly_dominates


def test_baseline_dominance():
    result = make_comparison((105.0, 110.0, 150.0))

    assert result.baseline_weakly_dominates
    assert not result.alternative_weakly_dominates


def test_no_dominance_with_tradeoffs():
    result = make_comparison()

    assert not result.baseline_weakly_dominates
    assert not result.alternative_weakly_dominates


def test_identical_outcomes_do_not_dominate():
    result = make_comparison((100.0, 110.0, 140.0))

    assert not result.baseline_weakly_dominates
    assert not result.alternative_weakly_dominates


def test_mismatched_probability_distribution():
    result = make_comparison()

    different = PitScenarioDistribution(
        (
            PitScenarioProbability("green", 0.4),
            PitScenarioProbability("vsc", 0.3),
            PitScenarioProbability("sc", 0.3),
        )
    )

    alternative = PitStrategyRiskModel().evaluate(
        make_times(
            strategy="b",
            distribution=different,
        )
    )

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            alternative=alternative,
        )


def test_mismatched_risk_configuration():
    result = make_comparison()

    alternative = replace(
        result.alternative,
        configuration=PitRiskConfig(confidence_level=0.9),
    )

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            alternative=alternative,
        )


def test_same_strategy_comparison_rejected():
    result = make_comparison()

    with pytest.raises(PitUncertaintyError):
        replace(
            result,
            alternative=result.baseline,
        )


def test_deterministic_risk_fingerprint():
    model = PitStrategyRiskModel()

    first = model.evaluate(make_times())
    second = model.evaluate(make_times())

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_deterministic_comparison_fingerprint():
    assert make_comparison().fingerprint() == (make_comparison().fingerprint())


def test_probability_evidence_boundary():
    result = make_distribution()

    assert result.payload()["probabilities_calibrated"] is False

    assert result.payload()["deployment_authorized"] is False


def test_risk_evidence_boundary():
    result = PitStrategyRiskModel().evaluate(make_times())

    assert not result.deployment_authorized

    assert result.payload()["predictive_coverage_validated"] is False


def test_comparison_evidence_boundary():
    payload = make_comparison().payload()

    assert payload["causal_effect_established"] is False
    assert payload["probabilities_calibrated"] is False
    assert payload["deployment_authorized"] is False
