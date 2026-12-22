import pytest
from test_tyre_hierarchical_model import (
    make_config,
    make_hierarchy_dataset,
    make_inventory,
)

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
)
from f1_rsai.modeling.tyre_life_contract import (
    TyreLifeConfig,
)
from f1_rsai.modeling.tyre_life_estimator import (
    TyreLifeEstimator,
)

HARD = TyreDegradationCompound.HARD


@pytest.fixture(scope="module")
def hierarchy():
    dataset = make_hierarchy_dataset()

    return TyreHierarchicalModel(make_config()).fit(
        dataset,
        make_inventory(dataset),
    )


def test_hierarchy_forecast_matches_prediction(hierarchy):
    result = TyreLifeEstimator().estimate_from_hierarchy(
        hierarchy,
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        current_age_laps=10,
        reference_age_laps=5,
    )

    assert result.forecast

    for point in result.forecast:
        prediction = hierarchy.predict(
            HARD,
            driver_id="D00",
            circuit_id="circuit_a",
            tyre_age_laps=float(point.tyre_age_laps),
            reference_age_laps=5.0,
        )

        assert point.total_degradation_seconds == pytest.approx(prediction.degradation_seconds)

        assert point.marginal_rate_seconds_per_lap == pytest.approx(
            prediction.marginal_rate_seconds_per_lap
        )


def test_hierarchy_unknown_groups_preserve_baseline(hierarchy):
    estimator = TyreLifeEstimator()

    result = estimator.estimate_from_hierarchy(
        hierarchy,
        HARD,
        driver_id="unknown_driver",
        circuit_id="unknown_circuit",
        current_age_laps=10,
        reference_age_laps=5,
    )

    linear = hierarchy.baseline.linear_result.estimate_for(HARD)

    assert linear.fit is not None

    summary = linear.fit.summary

    direct = estimator.estimate(
        linear.curve,
        current_age_laps=10,
        reference_age_laps=5,
        observed_minimum_age_laps=(summary.minimum_observed_age_laps),
        observed_maximum_age_laps=(summary.maximum_observed_age_laps),
    )

    assert result == direct


def test_hierarchy_extrapolation_policy_preserved(hierarchy):
    result = TyreLifeEstimator(
        TyreLifeConfig(
            allow_extrapolation=True,
        )
    ).estimate_from_hierarchy(
        hierarchy,
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        current_age_laps=10,
        reference_age_laps=5,
    )

    assert not result.configuration.allow_extrapolation
    assert not result.extrapolated


@pytest.mark.parametrize(
    "kind",
    [
        TyreDegradationModelKind.QUADRATIC,
        TyreDegradationModelKind.PIECEWISE,
    ],
)
def test_nonlinear_hierarchy_integration(kind):
    dataset = make_hierarchy_dataset()

    model = TyreHierarchicalModel(make_config(model_kind=kind)).fit(
        dataset,
        make_inventory(dataset),
    )

    result = TyreLifeEstimator().estimate_from_hierarchy(
        model,
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        current_age_laps=10,
        reference_age_laps=5,
    )

    assert result.forecast

    for point in result.forecast:
        prediction = model.predict(
            HARD,
            driver_id="D00",
            circuit_id="circuit_a",
            tyre_age_laps=float(point.tyre_age_laps),
            reference_age_laps=5.0,
        )

        assert point.total_degradation_seconds == pytest.approx(prediction.degradation_seconds)


def test_adjusted_exponential_requires_composite_curve():
    dataset = make_hierarchy_dataset()

    model = TyreHierarchicalModel(
        make_config(
            model_kind=TyreDegradationModelKind.EXPONENTIAL,
        )
    ).fit(
        dataset,
        make_inventory(dataset),
    )

    with pytest.raises(
        TyreDegradationError,
        match="composite",
    ):
        TyreLifeEstimator().estimate_from_hierarchy(
            model,
            HARD,
            driver_id="D00",
            circuit_id="circuit_a",
            current_age_laps=10,
            reference_age_laps=5,
        )


def test_unadjusted_exponential_hierarchy_supported():
    dataset = make_hierarchy_dataset()

    model = TyreHierarchicalModel(
        make_config(
            model_kind=TyreDegradationModelKind.EXPONENTIAL,
        )
    ).fit(
        dataset,
        make_inventory(dataset),
    )

    result = TyreLifeEstimator().estimate_from_hierarchy(
        model,
        HARD,
        driver_id="unknown_driver",
        circuit_id="unknown_circuit",
        current_age_laps=10,
        reference_age_laps=5,
    )

    assert result.forecast

    for point in result.forecast:
        prediction = model.predict(
            HARD,
            driver_id="unknown_driver",
            circuit_id="unknown_circuit",
            tyre_age_laps=float(point.tyre_age_laps),
            reference_age_laps=5.0,
        )

        assert point.total_degradation_seconds == pytest.approx(prediction.degradation_seconds)
