import itertools
from dataclasses import replace

import numpy as np
import pytest

from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_context_contract import (
    TyreContextConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    TyreStintIdentity,
)
from f1_rsai.modeling.tyre_degradation_math import (
    relative_degradation,
)
from f1_rsai.modeling.tyre_feature_contract import (
    TyreFeatureDataset,
    TyrePaceObservation,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
    TyreLinearFitMethod,
)
from f1_rsai.modeling.tyre_linear_model import (
    TyreLinearModel,
)
from f1_rsai.modeling.tyre_nonlinear_contract import (
    NONLINEAR_MODEL_KINDS,
    TyreNonlinearFitConfig,
)
from f1_rsai.modeling.tyre_nonlinear_model import (
    TyreNonlinearModel,
    weighted_objective,
)


def make_dataset(
    curve=None,
    *,
    races=3,
    laps=18,
    initial_age=3,
    outlier=0.0,
):
    if curve is None:
        curve = TyreDegradationCurve(
            kind=TyreDegradationModelKind.QUADRATIC,
            linear_rate_seconds_per_lap=0.04,
            quadratic_rate_seconds_per_lap_squared=0.002,
        )

    observations = []

    for race in range(1, races + 1):
        for driver in range(1, 3):
            identity = TyreStintIdentity(
                season=2024,
                round_number=race,
                driver_id=f"driver_{driver}",
                stint_number=1,
            )

            reference_age = initial_age + driver - 1

            for elapsed in range(laps):
                age = reference_age + elapsed

                change = relative_degradation(
                    curve,
                    float(age),
                    reference_age_laps=float(reference_age),
                )

                if race == 1 and driver == 1 and elapsed == laps - 1:
                    change += outlier

                observations.append(
                    TyrePaceObservation(
                        identity=identity,
                        compound=TyreDegradationCompound.MEDIUM,
                        reference_race_lap=10,
                        race_lap=10 + elapsed,
                        reference_age_laps=reference_age,
                        tyre_age_laps=age,
                        reference_lap_time_seconds=96.0,
                        lap_time_seconds=96.0 + change,
                        reference_completed_at_seconds=1000.0,
                        completed_at_seconds=(1000.0 + elapsed * 100.0),
                    )
                )

    features = TyreFeatureDataset(
        source_dataset_fingerprint="1" * 64,
        extraction_fingerprint="2" * 64,
        configuration_fingerprint="3" * 64,
        observations=tuple(observations),
        feature_rows=(),
        training_rows=(),
    )

    return TyreContextAdjuster(TyreContextConfig(enable_fuel_adjustment=False)).adjust(features)


@pytest.fixture(scope="module")
def quadratic_result():
    return TyreNonlinearModel().fit(make_dataset())


def test_default_configuration():
    config = TyreNonlinearFitConfig()

    assert config.selection.minimum_training_races == 3
    assert config.exponential_grid_size == 25
    assert config.maximum_supported_age_laps == 80


@pytest.mark.parametrize(
    "field",
    [
        "maximum_quadratic_rate",
        "maximum_exponential_scale",
        "minimum_exponential_growth",
        "maximum_exponential_growth",
        "maximum_cliff_rate",
        "optimization_tolerance",
    ],
)
@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_numeric_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreNonlinearFitConfig(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "minimum_cliff_age_laps",
        "maximum_cliff_age_laps",
        "minimum_cliff_side_observations",
        "maximum_function_evaluations",
        "maximum_supported_age_laps",
        "exponential_grid_size",
    ],
)
@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5],
)
def test_invalid_integer_configuration(field, value):
    with pytest.raises(TyreDegradationError):
        TyreNonlinearFitConfig(**{field: value})


def test_invalid_growth_bounds():
    with pytest.raises(TyreDegradationError):
        TyreNonlinearFitConfig(minimum_exponential_growth=0.3)


def test_invalid_cliff_bounds():
    with pytest.raises(TyreDegradationError):
        TyreNonlinearFitConfig(minimum_cliff_age_laps=51)


def test_cliff_outside_supported_age():
    with pytest.raises(TyreDegradationError):
        TyreNonlinearFitConfig(maximum_supported_age_laps=40)


def test_exponential_domain_guard():
    with pytest.raises(TyreDegradationError):
        TyreNonlinearFitConfig(maximum_exponential_growth=2.0)


@pytest.mark.parametrize(
    "value",
    [1e-20, 1.0, 2.0],
)
def test_invalid_tolerance(value):
    with pytest.raises(TyreDegradationError):
        TyreNonlinearFitConfig(optimization_tolerance=value)


def test_configuration_fingerprint():
    config = TyreNonlinearFitConfig()

    changed = replace(
        config,
        maximum_quadratic_rate=0.04,
    )

    assert config.fingerprint != changed.fingerprint


def test_squared_objective():
    result = weighted_objective(
        np.asarray([1.0, 2.0]),
        np.asarray([0.5, 0.5]),
        method=TyreLinearFitMethod.LEAST_SQUARES,
        delta=1.0,
    )

    assert result == pytest.approx(1.25)


def test_huber_objective():
    result = weighted_objective(
        np.asarray([0.5, 3.0]),
        np.asarray([0.5, 0.5]),
        method=TyreLinearFitMethod.HUBER,
        delta=1.0,
    )

    assert result == pytest.approx(1.3125)


def test_huber_symmetry():
    weights = np.asarray([0.25, 0.75])

    positive = weighted_objective(
        np.asarray([2.0, 4.0]),
        weights,
        method=TyreLinearFitMethod.HUBER,
        delta=1.0,
    )

    negative = weighted_objective(
        np.asarray([-2.0, -4.0]),
        weights,
        method=TyreLinearFitMethod.HUBER,
        delta=1.0,
    )

    assert positive == negative


@pytest.mark.parametrize(
    "residuals, weights",
    [
        ([], []),
        ([1.0], [1.0, 2.0]),
        ([float("nan")], [1.0]),
        ([1.0], [-1.0]),
        ([1.0], [0.0]),
        ([1.0], [float("inf")]),
    ],
)
def test_invalid_objective_arrays(residuals, weights):
    with pytest.raises(TyreDegradationError):
        weighted_objective(
            np.asarray(residuals),
            np.asarray(weights),
            method=TyreLinearFitMethod.HUBER,
            delta=1.0,
        )


def test_candidate_inventory(quadratic_result):
    assert quadratic_result.candidate_count == 3

    assert (
        tuple(candidate.kind for candidate in quadratic_result.candidates) == NONLINEAR_MODEL_KINDS
    )


def test_quadratic_coefficient_recovery(
    quadratic_result,
):
    candidate = quadratic_result.candidate(TyreDegradationModelKind.QUADRATIC)

    assert candidate.curve.linear_rate_seconds_per_lap == pytest.approx(0.04, abs=1e-5)

    assert candidate.curve.quadratic_rate_seconds_per_lap_squared == pytest.approx(0.002, abs=1e-5)

    assert candidate.weighted_rmse_seconds < 1e-5


def test_exponential_coefficient_recovery():
    curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.EXPONENTIAL,
        exponential_scale_seconds=0.8,
        exponential_growth_per_lap=0.06,
    )

    result = TyreNonlinearModel().fit(make_dataset(curve))

    candidate = result.candidate(TyreDegradationModelKind.EXPONENTIAL)

    assert candidate.curve.exponential_scale_seconds == pytest.approx(0.8, abs=1e-3)

    assert candidate.curve.exponential_growth_per_lap == pytest.approx(0.06, abs=1e-4)

    assert candidate.weighted_rmse_seconds < 1e-4


def test_piecewise_coefficient_recovery():
    curve = TyreDegradationCurve(
        kind=TyreDegradationModelKind.PIECEWISE,
        linear_rate_seconds_per_lap=0.04,
        cliff_age_laps=12.0,
        cliff_rate_seconds_per_lap=0.15,
    )

    result = TyreNonlinearModel().fit(make_dataset(curve))

    candidate = result.candidate(TyreDegradationModelKind.PIECEWISE)

    assert candidate.curve.cliff_age_laps == 12.0

    assert candidate.curve.linear_rate_seconds_per_lap == pytest.approx(0.04, abs=1e-5)

    assert candidate.curve.cliff_rate_seconds_per_lap == pytest.approx(0.15, abs=1e-5)

    assert candidate.weighted_rmse_seconds < 1e-5


def test_least_squares_configuration():
    config = TyreNonlinearFitConfig(
        selection=TyreLinearFitConfig(method=TyreLinearFitMethod.LEAST_SQUARES)
    )

    result = TyreNonlinearModel(config).fit(make_dataset())

    candidate = result.candidate(TyreDegradationModelKind.QUADRATIC)

    assert candidate.weighted_rmse_seconds < 1e-5


def test_shared_fitting_inventory(
    quadratic_result,
):
    baseline = TyreLinearModel().fit(make_dataset())

    assert quadratic_result.linear_summary == baseline.summary

    assert quadratic_result.linear_model_fingerprint == baseline.fingerprint


def test_reference_relative_predictions(
    quadratic_result,
):
    for candidate in quadratic_result.candidates:
        assert (
            relative_degradation(
                candidate.curve,
                10.0,
                reference_age_laps=10.0,
            )
            == 0.0
        )


def test_monotonic_predictions(
    quadratic_result,
):
    for candidate in quadratic_result.candidates:
        values = [
            relative_degradation(
                candidate.curve,
                float(age),
                reference_age_laps=5.0,
            )
            for age in range(5, 25)
        ]

        assert all(first <= second for first, second in itertools.pairwise(values))


def test_used_tyre_reference_recovery():
    result = TyreNonlinearModel().fit(make_dataset(initial_age=10))

    candidate = result.candidate(TyreDegradationModelKind.QUADRATIC)

    assert candidate.curve.quadratic_rate_seconds_per_lap_squared == pytest.approx(0.002, abs=1e-5)


def test_extreme_outlier_screening():
    result = TyreNonlinearModel().fit(make_dataset(outlier=50.0))

    assert result.linear_summary.training_observations == 101

    candidate = result.candidate(TyreDegradationModelKind.QUADRATIC)

    assert candidate.weighted_rmse_seconds < 1e-5


def test_insufficient_races():
    with pytest.raises(
        TyreDegradationError,
        match="Insufficient training races",
    ):
        TyreNonlinearModel().fit(make_dataset(races=1))


def test_unsupported_training_age():
    config = TyreNonlinearFitConfig(maximum_supported_age_laps=50)

    with pytest.raises(
        TyreDegradationError,
        match="exceeds supported domain",
    ):
        TyreNonlinearModel(config).fit(make_dataset(initial_age=40))


def test_unsupported_piecewise_breakpoint():
    config = TyreNonlinearFitConfig(
        minimum_cliff_age_laps=40,
        maximum_cliff_age_laps=50,
    )

    with pytest.raises(
        TyreDegradationError,
        match="No supported piecewise breakpoint",
    ):
        TyreNonlinearModel(config).fit(make_dataset())


def test_nonconvergence_rejected():
    config = TyreNonlinearFitConfig(maximum_function_evaluations=1)

    with pytest.raises(
        TyreDegradationError,
        match="did not converge",
    ):
        TyreNonlinearModel(config).fit(make_dataset())


def test_finite_metrics(quadratic_result):
    for candidate in quadratic_result.candidates:
        assert np.isfinite(candidate.weighted_mae_seconds)

        assert np.isfinite(candidate.weighted_rmse_seconds)

        assert np.isfinite(candidate.weighted_bias_seconds)

        assert np.isfinite(candidate.weighted_objective)


def test_search_accounting(quadratic_result):
    for candidate in quadratic_result.candidates:
        assert 1 <= candidate.successful_searches <= candidate.attempted_searches

        assert candidate.function_evaluations > 0


def test_missing_candidate(quadratic_result):
    with pytest.raises(TyreDegradationError):
        quadratic_result.candidate(TyreDegradationModelKind.LINEAR)


def test_duplicate_candidates_rejected(
    quadratic_result,
):
    with pytest.raises(TyreDegradationError):
        replace(
            quadratic_result,
            candidates=(
                quadratic_result.candidates[0],
                quadratic_result.candidates[0],
                quadratic_result.candidates[2],
            ),
        )


def test_invalid_candidate_metrics(
    quadratic_result,
):
    with pytest.raises(TyreDegradationError):
        replace(
            quadratic_result.candidates[0],
            weighted_rmse_seconds=-1.0,
        )


def test_source_fingerprint_mismatch(
    quadratic_result,
):
    with pytest.raises(TyreDegradationError):
        replace(
            quadratic_result,
            adjusted_dataset_fingerprint="9" * 64,
        )


def test_deterministic_fit(quadratic_result):
    repeated = TyreNonlinearModel().fit(make_dataset())

    assert repeated == quadratic_result

    assert repeated.fingerprint == quadratic_result.fingerprint


def test_input_dataset_unchanged():
    dataset = make_dataset()

    original = dataset.fingerprint

    TyreNonlinearModel().fit(dataset)

    assert dataset.fingerprint == original


def test_training_ranking_not_model_selection(
    quadratic_result,
):
    payload = quadratic_result.payload()

    assert payload["champion_selected"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False


def test_lowest_training_rmse(
    quadratic_result,
):
    candidate = quadratic_result.lowest_training_rmse

    assert candidate.weighted_rmse_seconds == min(
        item.weighted_rmse_seconds for item in quadratic_result.candidates
    )
