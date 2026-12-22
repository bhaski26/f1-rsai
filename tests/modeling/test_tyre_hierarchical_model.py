from dataclasses import replace

import pytest
from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    TyreDegradationModelKind,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreCircuitInventory,
    TyreHierarchicalConfig,
    TyreHierarchyEffect,
    TyreHierarchyLevel,
    TyreHierarchyStatus,
    TyreRaceCircuit,
)
from f1_rsai.modeling.tyre_hierarchical_model import (
    TyreHierarchicalModel,
    regularized_rate_adjustment,
)

HARD = TyreDegradationCompound.HARD


def make_hierarchy_dataset(
    *,
    driver_effects=True,
    circuit_effects=True,
):
    dataset = make_mixed_dataset(
        compounds=(HARD,),
        races=6,
        laps=22,
    )

    observations = []

    for row in dataset.observations:
        observation = row.observation
        identity = observation.identity

        driver_rate = 0.0
        circuit_rate = 0.0

        if driver_effects:
            driver_rate = 0.012 if identity.driver_id.endswith("0") else -0.012

        if circuit_effects:
            circuit_rate = 0.008 if identity.round_number % 2 else -0.008

        change = (driver_rate + circuit_rate) * observation.age_since_reference

        observations.append(
            replace(
                row,
                observation=replace(
                    observation,
                    lap_time_seconds=(observation.lap_time_seconds + change),
                ),
            )
        )

    return replace(
        dataset,
        observations=tuple(observations),
    )


def make_inventory(dataset):
    return TyreCircuitInventory(
        source_dataset_fingerprint=(dataset.source_dataset_fingerprint),
        races=tuple(
            TyreRaceCircuit(
                season=2024,
                round_number=round_number,
                circuit_id=("circuit_a" if round_number % 2 else "circuit_b"),
            )
            for round_number in range(1, 7)
        ),
    )


def make_config(**kwargs):
    configuration = TyreHierarchicalConfig(
        circuit_regularization=0.001,
        driver_regularization=0.001,
    )

    return replace(configuration, **kwargs)


@pytest.fixture(scope="module")
def fitted_hierarchy():
    dataset = make_hierarchy_dataset()

    return TyreHierarchicalModel(make_config()).fit(
        dataset,
        make_inventory(dataset),
    )


def test_regularized_adjustment_exact():
    adjustment = regularized_rate_adjustment(
        (1.0, 2.0),
        (0.2, 0.4),
        (1.0, 1.0),
        regularization=5.0,
        lower_bound=-1.0,
        upper_bound=1.0,
    )

    assert adjustment == pytest.approx(0.1)


def test_regularization_shrinks_adjustment():
    weak = regularized_rate_adjustment(
        (1.0, 2.0),
        (0.2, 0.4),
        (1.0, 1.0),
        regularization=0.01,
        lower_bound=-1.0,
        upper_bound=1.0,
    )

    strong = regularized_rate_adjustment(
        (1.0, 2.0),
        (0.2, 0.4),
        (1.0, 1.0),
        regularization=100.0,
        lower_bound=-1.0,
        upper_bound=1.0,
    )

    assert 0 < strong < weak < 0.2


@pytest.mark.parametrize(
    ("residual", "expected"),
    [
        (10.0, 0.5),
        (-10.0, -0.5),
    ],
)
def test_adjustment_bounds(residual, expected):
    result = regularized_rate_adjustment(
        (1.0,),
        (residual,),
        (1.0,),
        regularization=0.1,
        lower_bound=-0.5,
        upper_bound=0.5,
    )

    assert result == expected


@pytest.mark.parametrize(
    "regularization",
    [0.0, -1.0, float("inf"), float("nan")],
)
def test_invalid_regularization(regularization):
    with pytest.raises(TyreDegradationError):
        regularized_rate_adjustment(
            (1.0,),
            (0.2,),
            (1.0,),
            regularization=regularization,
            lower_bound=-1.0,
            upper_bound=1.0,
        )


def test_driver_effect_recovery(fitted_hierarchy):
    first = fitted_hierarchy.effect_for(
        TyreHierarchyLevel.DRIVER,
        HARD,
        "D00",
    )

    second = fitted_hierarchy.effect_for(
        TyreHierarchyLevel.DRIVER,
        HARD,
        "D01",
    )

    assert first.status == TyreHierarchyStatus.ESTIMATED
    assert second.status == TyreHierarchyStatus.ESTIMATED

    difference = first.adjustment_seconds_per_lap - second.adjustment_seconds_per_lap

    assert difference == pytest.approx(
        0.024,
        abs=0.002,
    )


def test_circuit_effect_recovery(fitted_hierarchy):
    first = fitted_hierarchy.effect_for(
        TyreHierarchyLevel.CIRCUIT,
        HARD,
        "circuit_a",
    )

    second = fitted_hierarchy.effect_for(
        TyreHierarchyLevel.CIRCUIT,
        HARD,
        "circuit_b",
    )

    assert first.status == TyreHierarchyStatus.ESTIMATED
    assert second.status == TyreHierarchyStatus.ESTIMATED

    difference = first.adjustment_seconds_per_lap - second.adjustment_seconds_per_lap

    assert difference == pytest.approx(
        0.016,
        abs=0.002,
    )


def test_training_rmse_improves(fitted_hierarchy):
    summary = fitted_hierarchy.summary

    assert summary.hierarchical_weighted_rmse_seconds < summary.baseline_weighted_rmse_seconds

    assert summary.hierarchical_objective < summary.baseline_objective


def test_training_inventory(fitted_hierarchy):
    summary = fitted_hierarchy.summary

    assert summary.training_races == 6
    assert summary.training_stints == 12
    assert summary.training_observations == 252
    assert summary.converged


def test_unknown_driver_fallback(fitted_hierarchy):
    effect = fitted_hierarchy.effect_for(
        TyreHierarchyLevel.DRIVER,
        HARD,
        "unknown_driver",
    )

    assert effect.status == TyreHierarchyStatus.UNKNOWN_GROUP
    assert effect.adjustment_seconds_per_lap == 0.0


def test_unknown_circuit_fallback(fitted_hierarchy):
    effect = fitted_hierarchy.effect_for(
        TyreHierarchyLevel.CIRCUIT,
        HARD,
        "unknown_circuit",
    )

    assert effect.status == TyreHierarchyStatus.UNKNOWN_GROUP
    assert effect.adjustment_seconds_per_lap == 0.0


def test_prediction_components_reconcile(fitted_hierarchy):
    prediction = fitted_hierarchy.predict(
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        tyre_age_laps=15.0,
        reference_age_laps=5.0,
    )

    expected = prediction.baseline_degradation_seconds + 10.0 * (
        prediction.circuit_effect.adjustment_seconds_per_lap
        + prediction.driver_effect.adjustment_seconds_per_lap
    )

    assert prediction.degradation_seconds == pytest.approx(expected)


def test_unknown_groups_use_baseline(fitted_hierarchy):
    prediction = fitted_hierarchy.predict(
        HARD,
        driver_id="new_driver",
        circuit_id="new_circuit",
        tyre_age_laps=15.0,
        reference_age_laps=5.0,
    )

    assert prediction.degradation_seconds == pytest.approx(prediction.baseline_degradation_seconds)


def test_reference_age_prediction_is_zero(fitted_hierarchy):
    prediction = fitted_hierarchy.predict(
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        tyre_age_laps=10.0,
        reference_age_laps=10.0,
    )

    assert prediction.degradation_seconds == 0.0


def test_monotonic_predictions(fitted_hierarchy):
    for driver in (
        "D00",
        "D01",
        "new_driver",
    ):
        for circuit in (
            "circuit_a",
            "circuit_b",
            "new_circuit",
        ):
            predictions = [
                fitted_hierarchy.predict(
                    HARD,
                    driver_id=driver,
                    circuit_id=circuit,
                    tyre_age_laps=float(age),
                    reference_age_laps=5.0,
                ).degradation_seconds
                for age in range(5, 23)
            ]

            assert predictions == sorted(predictions)


def test_extrapolation_rejected(fitted_hierarchy):
    with pytest.raises(
        TyreDegradationError,
        match="extrapolate",
    ):
        fitted_hierarchy.predict(
            HARD,
            driver_id="D00",
            circuit_id="circuit_a",
            tyre_age_laps=40.0,
            reference_age_laps=5.0,
        )


def test_extrapolation_explicitly_enabled(fitted_hierarchy):
    result = replace(
        fitted_hierarchy,
        configuration=replace(
            fitted_hierarchy.configuration,
            allow_extrapolation=True,
        ),
    )

    prediction = result.predict(
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        tyre_age_laps=40.0,
        reference_age_laps=5.0,
    )

    assert prediction.extrapolated


def test_age_before_reference_rejected(fitted_hierarchy):
    with pytest.raises(TyreDegradationError):
        fitted_hierarchy.predict(
            HARD,
            driver_id="D00",
            circuit_id="circuit_a",
            tyre_age_laps=4.0,
            reference_age_laps=5.0,
        )


def test_prediction_age_limit(fitted_hierarchy):
    with pytest.raises(TyreDegradationError):
        fitted_hierarchy.predict(
            HARD,
            driver_id="D00",
            circuit_id="circuit_a",
            tyre_age_laps=81.0,
            reference_age_laps=5.0,
        )


def test_sparse_groups_are_shrunk_to_zero():
    dataset = make_hierarchy_dataset()

    result = TyreHierarchicalModel(
        make_config(
            minimum_driver_races=7,
            minimum_driver_stints=7,
            minimum_circuit_races=4,
        )
    ).fit(
        dataset,
        make_inventory(dataset),
    )

    assert result.effects

    for effect in result.effects:
        assert effect.status == TyreHierarchyStatus.INSUFFICIENT_EVIDENCE

        assert effect.adjustment_seconds_per_lap == 0.0

    assert (
        result.summary.hierarchical_weighted_rmse_seconds
        == result.summary.baseline_weighted_rmse_seconds
    )


def test_missing_circuit_mapping():
    dataset = make_hierarchy_dataset()

    inventory = make_inventory(dataset)

    incomplete = replace(
        inventory,
        races=inventory.races[:-1],
    )

    with pytest.raises(
        TyreDegradationError,
        match="Missing circuit mapping",
    ):
        TyreHierarchicalModel().fit(
            dataset,
            incomplete,
        )


def test_circuit_source_mismatch():
    dataset = make_hierarchy_dataset()

    inventory = replace(
        make_inventory(dataset),
        source_dataset_fingerprint="f" * 64,
    )

    with pytest.raises(
        TyreDegradationError,
        match="provenance mismatch",
    ):
        TyreHierarchicalModel().fit(
            dataset,
            inventory,
        )


def test_duplicate_circuit_mapping_rejected():
    dataset = make_hierarchy_dataset()
    inventory = make_inventory(dataset)

    with pytest.raises(TyreDegradationError):
        replace(
            inventory,
            races=inventory.races + (inventory.races[-1],),
        )


def test_empty_circuit_inventory():
    with pytest.raises(TyreDegradationError):
        TyreCircuitInventory(
            source_dataset_fingerprint="a" * 64,
            races=(),
        )


def test_invalid_circuit_identifier():
    with pytest.raises(TyreDegradationError):
        TyreRaceCircuit(
            season=2024,
            round_number=1,
            circuit_id="",
        )


@pytest.mark.parametrize(
    "kind",
    [
        TyreDegradationModelKind.QUADRATIC,
        TyreDegradationModelKind.EXPONENTIAL,
        TyreDegradationModelKind.PIECEWISE,
    ],
)
def test_nonlinear_baseline_support(kind):
    dataset = make_hierarchy_dataset()

    result = TyreHierarchicalModel(make_config(model_kind=kind)).fit(
        dataset,
        make_inventory(dataset),
    )

    prediction = result.predict(
        HARD,
        driver_id="D00",
        circuit_id="circuit_a",
        tyre_age_laps=15.0,
        reference_age_laps=5.0,
    )

    assert prediction.degradation_seconds >= 0.0

    assert (
        result.baseline.curve_for(
            HARD,
            kind,
        ).kind
        == kind
    )


def test_no_effects_without_group_differences():
    dataset = make_hierarchy_dataset(
        driver_effects=False,
        circuit_effects=False,
    )

    result = TyreHierarchicalModel(make_config()).fit(
        dataset,
        make_inventory(dataset),
    )

    for effect in result.effects:
        assert effect.adjustment_seconds_per_lap == pytest.approx(
            0.0,
            abs=1e-8,
        )


def test_deterministic_fit(fitted_hierarchy):
    dataset = make_hierarchy_dataset()

    repeated = TyreHierarchicalModel(make_config()).fit(
        dataset,
        make_inventory(dataset),
    )

    assert repeated == fitted_hierarchy

    assert repeated.fingerprint() == fitted_hierarchy.fingerprint()


def test_stronger_regularization_reduces_effects(
    fitted_hierarchy,
):
    dataset = make_hierarchy_dataset()

    result = TyreHierarchicalModel(
        make_config(
            circuit_regularization=1000.0,
            driver_regularization=1000.0,
        )
    ).fit(
        dataset,
        make_inventory(dataset),
    )

    weak = sum(abs(effect.adjustment_seconds_per_lap) for effect in fitted_hierarchy.effects)

    strong = sum(abs(effect.adjustment_seconds_per_lap) for effect in result.effects)

    assert strong < weak


def test_nonconvergence_rejected(monkeypatch):
    from types import SimpleNamespace

    from f1_rsai.modeling import tyre_hierarchical_model

    dataset = make_hierarchy_dataset()

    calls = []

    def unsuccessful_solver(*args, **kwargs):
        calls.append(kwargs)

        return SimpleNamespace(
            success=False,
            nit=1,
        )

    monkeypatch.setattr(
        tyre_hierarchical_model,
        "lsq_linear",
        unsuccessful_solver,
    )

    model = TyreHierarchicalModel(
        make_config(
            maximum_iterations=1,
            convergence_tolerance=1e-14,
        )
    )

    with pytest.raises(
        TyreDegradationError,
        match="failed to converge",
    ):
        model.fit(
            dataset,
            make_inventory(dataset),
        )

    assert len(calls) == 1
    assert calls[0]["max_iter"] == 1
    assert calls[0]["tol"] == 1e-14
    assert calls[0]["method"] == "bvls"


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_configuration_regularization(value):
    with pytest.raises(TyreDegradationError):
        TyreHierarchicalConfig(circuit_regularization=value)


def test_invalid_configuration_evidence():
    with pytest.raises(TyreDegradationError):
        TyreHierarchicalConfig(
            minimum_driver_races=10,
            minimum_driver_stints=5,
        )


def test_unsupported_effect_cannot_be_nonzero():
    with pytest.raises(TyreDegradationError):
        TyreHierarchyEffect(
            level=TyreHierarchyLevel.DRIVER,
            compound=HARD,
            group_id="D00",
            status=TyreHierarchyStatus.INSUFFICIENT_EVIDENCE,
            training_races=1,
            training_stints=1,
            training_observations=10,
            adjustment_seconds_per_lap=0.1,
        )


def test_no_deployment_authorization(fitted_hierarchy):
    payload = fitted_hierarchy.payload()

    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False
    assert payload["causal_driver_effects_established"] is False
