from dataclasses import replace

import pytest

from f1_rsai.modeling.tyre_compound_model import (
    TyreCompoundFitStatus,
    TyreCompoundModel,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearConfig,
    TyreCompoundNonlinearModel,
    compound_subset,
    supported_breakpoints,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
    TyreContextConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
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
from f1_rsai.modeling.tyre_nonlinear_contract import (
    NONLINEAR_MODEL_KINDS,
    TyreNonlinearFitConfig,
)
from f1_rsai.modeling.tyre_nonlinear_model import (
    TyreNonlinearModel,
)

COMPOUNDS = (
    TyreDegradationCompound.SOFT,
    TyreDegradationCompound.MEDIUM,
    TyreDegradationCompound.HARD,
)

RATES = {
    TyreDegradationCompound.SOFT: 0.16,
    TyreDegradationCompound.MEDIUM: 0.09,
    TyreDegradationCompound.HARD: 0.04,
}

QUADRATIC_RATES = {
    TyreDegradationCompound.SOFT: 0.004,
    TyreDegradationCompound.MEDIUM: 0.002,
    TyreDegradationCompound.HARD: 0.001,
}


def make_mixed_dataset(
    *,
    kind=TyreDegradationModelKind.LINEAR,
    compounds=COMPOUNDS,
    races=3,
    laps=22,
    sparse_compound=None,
    sparse_laps=6,
):
    observations = []

    for round_number in range(1, races + 1):
        for compound_index, compound in enumerate(compounds):
            for driver_index in range(2):
                identity = TyreStintIdentity(
                    season=2024,
                    round_number=round_number,
                    driver_id=f"D{compound_index}{driver_index}",
                    stint_number=1,
                )

                reference_age = 3 + driver_index
                reference_lap = 10
                reference_time = 95.0 + driver_index

                if kind == TyreDegradationModelKind.QUADRATIC:
                    curve = TyreDegradationCurve(
                        kind=kind,
                        linear_rate_seconds_per_lap=RATES[compound],
                        quadratic_rate_seconds_per_lap_squared=(QUADRATIC_RATES[compound]),
                    )

                else:
                    curve = TyreDegradationCurve(
                        kind=TyreDegradationModelKind.LINEAR,
                        linear_rate_seconds_per_lap=RATES[compound],
                    )

                count = sparse_laps if compound == sparse_compound else laps

                for elapsed in range(count):
                    age = reference_age + elapsed

                    change = relative_degradation(
                        curve,
                        age,
                        reference_age_laps=reference_age,
                    )

                    observations.append(
                        TyrePaceObservation(
                            identity=identity,
                            compound=compound,
                            reference_race_lap=reference_lap,
                            race_lap=reference_lap + elapsed,
                            reference_age_laps=reference_age,
                            tyre_age_laps=age,
                            reference_lap_time_seconds=reference_time,
                            lap_time_seconds=reference_time + change,
                            reference_completed_at_seconds=1000.0,
                            completed_at_seconds=(1000.0 + 100.0 * elapsed),
                        )
                    )

    dataset = TyreFeatureDataset(
        source_dataset_fingerprint="a" * 64,
        extraction_fingerprint="b" * 64,
        configuration_fingerprint="c" * 64,
        observations=tuple(
            sorted(
                observations,
                key=lambda row: row.row_key,
            )
        ),
        feature_rows=(),
        training_rows=(),
    )

    return TyreContextAdjuster(
        TyreContextConfig(
            enable_fuel_adjustment=False,
            enable_track_adjustment=False,
        )
    ).adjust(dataset)


def test_mixed_linear_rate_recovery():
    dataset = make_mixed_dataset()
    result = TyreCompoundModel().fit(dataset)

    for compound in COMPOUNDS:
        estimate = result.estimate_for(compound)

        assert estimate.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC

        assert estimate.curve.linear_rate_seconds_per_lap == pytest.approx(
            RATES[compound],
            abs=1e-9,
        )


def test_independent_quadratic_recovery():
    dataset = make_mixed_dataset(kind=TyreDegradationModelKind.QUADRATIC)

    result = TyreCompoundNonlinearModel().fit(dataset)

    for compound in COMPOUNDS:
        estimate = result.estimate_for(compound)

        assert estimate.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC

        curve = estimate.curve_for(TyreDegradationModelKind.QUADRATIC)

        assert curve.linear_rate_seconds_per_lap == pytest.approx(
            RATES[compound],
            abs=1e-5,
        )

        assert curve.quadratic_rate_seconds_per_lap_squared == pytest.approx(
            QUADRATIC_RATES[compound],
            abs=1e-6,
        )


def test_all_four_model_families_available():
    result = TyreCompoundNonlinearModel().fit(make_mixed_dataset())

    for compound in COMPOUNDS:
        for kind in TyreDegradationModelKind:
            curve = result.curve_for(compound, kind)

            assert curve.kind == kind


def test_compound_training_inventory():
    dataset = make_mixed_dataset()

    result = TyreCompoundNonlinearModel().fit(dataset)

    for compound in COMPOUNDS:
        estimate = result.estimate_for(compound)
        linear = result.linear_result.estimate_for(compound)

        assert estimate.fit is not None
        assert linear.fit is not None

        assert estimate.fit.linear_summary == linear.fit.summary

        assert estimate.fit.candidate_count == 3

        assert estimate.fit.linear_summary.training_races == 3

        assert estimate.fit.linear_summary.training_stints == 6


def test_subset_contains_only_requested_compound():
    dataset = make_mixed_dataset()

    subset = compound_subset(
        dataset,
        TyreDegradationCompound.SOFT,
    )

    assert isinstance(subset, AdjustedTyreDataset)

    assert {row.observation.compound for row in subset.observations} == {
        TyreDegradationCompound.SOFT
    }

    assert subset.fingerprint != dataset.fingerprint

    assert subset.source_dataset_fingerprint == dataset.source_dataset_fingerprint


def test_subset_provenance():
    dataset = make_mixed_dataset()

    result = TyreCompoundNonlinearModel().fit(dataset)

    for compound in COMPOUNDS:
        subset = compound_subset(dataset, compound)
        estimate = result.estimate_for(compound)

        assert subset is not None
        assert estimate.fit is not None

        assert estimate.subset_fingerprint == subset.fingerprint

        assert estimate.fit.adjusted_dataset_fingerprint == subset.fingerprint


def test_missing_compound_fallback():
    dataset = make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))

    result = TyreCompoundNonlinearModel().fit(dataset)

    for compound in (
        TyreDegradationCompound.SOFT,
        TyreDegradationCompound.MEDIUM,
    ):
        estimate = result.estimate_for(compound)

        assert estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK

        assert estimate.fit == result.pooled_fit

        assert estimate.fallback_reason == "missing_compound_observations"

        assert estimate.subset_fingerprint is None


def test_missing_compound_unavailable_without_fallback():
    dataset = make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))

    model = TyreCompoundNonlinearModel(TyreCompoundNonlinearConfig(allow_pooled_fallback=False))

    result = model.fit(dataset)

    estimate = result.estimate_for(TyreDegradationCompound.SOFT)

    assert estimate.status == TyreCompoundFitStatus.UNAVAILABLE

    assert estimate.fit is None

    with pytest.raises(TyreDegradationError):
        estimate.curve_for(TyreDegradationModelKind.QUADRATIC)


def test_insufficient_distinct_ages_fallback():
    dataset = make_mixed_dataset(
        sparse_compound=TyreDegradationCompound.SOFT,
        sparse_laps=6,
    )

    result = TyreCompoundNonlinearModel(
        TyreCompoundNonlinearConfig(minimum_distinct_training_ages=10)
    ).fit(dataset)

    estimate = result.estimate_for(TyreDegradationCompound.SOFT)

    assert estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK

    assert estimate.fallback_reason == "insufficient_distinct_training_ages"

    assert estimate.fit == result.pooled_fit


def test_insufficient_linear_evidence_fallback():
    dataset = make_mixed_dataset(
        sparse_compound=TyreDegradationCompound.SOFT,
        sparse_laps=4,
    )

    result = TyreCompoundNonlinearModel().fit(dataset)

    estimate = result.estimate_for(TyreDegradationCompound.SOFT)

    assert estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK

    assert estimate.fallback_reason == "insufficient_linear_training_evidence"


def test_breakpoint_support():
    configuration = TyreNonlinearFitConfig(
        minimum_cliff_age_laps=5,
        maximum_cliff_age_laps=15,
        minimum_cliff_side_observations=3,
    )

    ages = (4, 5, 6, 7, 8, 9, 10, 11)

    assert supported_breakpoints(
        ages,
        configuration,
    ) == (6, 7, 8)


def test_breakpoint_support_empty():
    configuration = TyreNonlinearFitConfig()

    assert (
        supported_breakpoints(
            (10, 10, 10),
            configuration,
        )
        == ()
    )


def test_insufficient_breakpoint_support_fallback():
    dataset = make_mixed_dataset(
        sparse_compound=TyreDegradationCompound.SOFT,
        sparse_laps=6,
    )

    result = TyreCompoundNonlinearModel(
        TyreCompoundNonlinearConfig(
            nonlinear_configuration=TyreNonlinearFitConfig(minimum_cliff_age_laps=12),
            minimum_distinct_training_ages=3,
        )
    ).fit(dataset)

    estimate = result.estimate_for(TyreDegradationCompound.SOFT)

    assert estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK

    assert estimate.fallback_reason == "insufficient_breakpoint_support"


def test_missing_subset():
    dataset = make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))

    assert (
        compound_subset(
            dataset,
            TyreDegradationCompound.SOFT,
        )
        is None
    )


@pytest.mark.parametrize(
    "compound",
    [
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.WET,
        TyreDegradationCompound.UNKNOWN,
    ],
)
def test_unsupported_subset_compound(compound):
    with pytest.raises(TyreDegradationError):
        compound_subset(
            make_mixed_dataset(),
            compound,
        )


@pytest.mark.parametrize(
    "value",
    [0, 1, 2, -1, True, 3.5],
)
def test_invalid_distinct_age_requirement(value):
    with pytest.raises(TyreDegradationError):
        TyreCompoundNonlinearConfig(minimum_distinct_training_ages=value)


def test_invalid_fallback_configuration():
    with pytest.raises(TyreDegradationError):
        TyreCompoundNonlinearConfig(allow_pooled_fallback=1)


def test_configuration_fingerprint():
    first = TyreCompoundNonlinearConfig()

    second = replace(
        first,
        minimum_distinct_training_ages=10,
    )

    assert first.fingerprint() != second.fingerprint()


def test_deterministic_result():
    dataset = make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))

    original = dataset.fingerprint

    model = TyreCompoundNonlinearModel()

    first = model.fit(dataset)
    second = model.fit(dataset)

    assert first == second

    assert first.fingerprint() == second.fingerprint()

    assert dataset.fingerprint == original


def test_complete_compound_inventory():
    result = TyreCompoundNonlinearModel().fit(
        make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))
    )

    assert len(result.estimates) == 3

    assert {estimate.compound for estimate in result.estimates} == DRY_TYRE_COMPOUNDS


def test_nonlinear_candidate_inventory():
    result = TyreCompoundNonlinearModel().fit(
        make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))
    )

    estimate = result.estimate_for(TyreDegradationCompound.HARD)

    assert estimate.fit is not None

    assert tuple(candidate.kind for candidate in estimate.fit.candidates) == NONLINEAR_MODEL_KINDS


def test_no_automatic_champion_or_deployment():
    result = TyreCompoundNonlinearModel().fit(
        make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))
    )

    payload = result.payload()

    assert payload["champion_selected"] is False
    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False


def test_invalid_fallback_provenance():
    result = TyreCompoundNonlinearModel().fit(
        make_mixed_dataset(compounds=(TyreDegradationCompound.HARD,))
    )

    estimate = result.estimate_for(TyreDegradationCompound.SOFT)

    with pytest.raises(TyreDegradationError):
        replace(
            estimate,
            fit=None,
        )


def test_numerical_failure_not_silently_replaced(monkeypatch):
    original_fit = TyreNonlinearModel.fit
    calls = 0

    def failing_fit(self, dataset):
        nonlocal calls

        calls += 1

        if calls == 2:
            raise TyreDegradationError("Injected numerical failure.")

        return original_fit(self, dataset)

    monkeypatch.setattr(
        TyreNonlinearModel,
        "fit",
        failing_fit,
    )

    with pytest.raises(
        TyreDegradationError,
        match="Injected numerical failure",
    ):
        TyreCompoundNonlinearModel().fit(make_mixed_dataset())

    assert calls == 2
