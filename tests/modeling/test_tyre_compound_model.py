from dataclasses import replace

import pytest
from test_tyre_linear_model import make_dataset

from f1_rsai.modeling.tyre_compound_model import (
    TyreCompoundFitConfig,
    TyreCompoundFitStatus,
    TyreCompoundModel,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreDataset,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    DRY_TYRE_COMPOUNDS,
    TyreDegradationCompound,
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
)


def compound_dataset(
    compound: TyreDegradationCompound,
) -> AdjustedTyreDataset:
    dataset = make_dataset()

    return replace(
        dataset,
        observations=tuple(
            replace(
                row,
                observation=replace(
                    row.observation,
                    compound=compound,
                ),
            )
            for row in dataset.observations
        ),
    )


@pytest.mark.parametrize(
    "compound",
    sorted(
        DRY_TYRE_COMPOUNDS,
        key=lambda item: item.value,
    ),
)
def test_independent_compound_fit(compound):
    dataset = compound_dataset(compound)
    result = TyreCompoundModel().fit(dataset)

    estimate = result.estimate_for(compound)

    assert estimate.status == TyreCompoundFitStatus.COMPOUND_SPECIFIC

    assert estimate.curve.linear_rate_seconds_per_lap == pytest.approx(0.08)

    assert estimate.training_races == 3
    assert estimate.training_stints == 6
    assert estimate.training_observations > 0


def test_missing_compound_uses_pooled_fallback():
    dataset = compound_dataset(TyreDegradationCompound.HARD)

    result = TyreCompoundModel().fit(dataset)

    estimate = result.estimate_for(TyreDegradationCompound.SOFT)

    assert estimate.status == TyreCompoundFitStatus.POOLED_FALLBACK

    assert estimate.source_observations == 0
    assert estimate.training_observations == 0
    assert estimate.training_stints == 0
    assert estimate.training_races == 0
    assert estimate.fit == result.pooled_fit


def test_fallback_can_be_disabled():
    dataset = compound_dataset(TyreDegradationCompound.HARD)

    model = TyreCompoundModel(TyreCompoundFitConfig(allow_pooled_fallback=False))

    estimate = model.fit(dataset).estimate_for(TyreDegradationCompound.SOFT)

    assert estimate.status == TyreCompoundFitStatus.UNAVAILABLE

    assert estimate.fit is None

    with pytest.raises(TyreDegradationError):
        _ = estimate.curve


@pytest.mark.parametrize(
    "compound",
    [
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.WET,
    ],
)
def test_unsupported_training_compounds(compound):
    dataset = compound_dataset(compound)

    with pytest.raises(
        TyreDegradationError,
        match="Compound model requires dry-tyre observations",
    ):
        TyreCompoundModel().fit(dataset)


def test_unknown_compound_rejected_by_observation_contract():
    with pytest.raises(
        TyreDegradationError,
        match="Pace observation requires a known compound",
    ):
        compound_dataset(TyreDegradationCompound.UNKNOWN)


@pytest.mark.parametrize(
    "compound",
    [
        TyreDegradationCompound.INTERMEDIATE,
        TyreDegradationCompound.WET,
        TyreDegradationCompound.UNKNOWN,
    ],
)
def test_unsupported_prediction_compound(compound):
    result = TyreCompoundModel().fit(compound_dataset(TyreDegradationCompound.HARD))

    with pytest.raises(
        TyreDegradationError,
        match="Unsupported compound",
    ):
        result.estimate_for(compound)


def test_minimum_global_evidence_enforced():
    dataset = compound_dataset(TyreDegradationCompound.HARD)

    model = TyreCompoundModel(
        TyreCompoundFitConfig(linear_configuration=TyreLinearFitConfig(minimum_training_races=4))
    )

    with pytest.raises(
        TyreDegradationError,
        match="Insufficient training races",
    ):
        model.fit(dataset)


def test_complete_compound_inventory():
    result = TyreCompoundModel().fit(compound_dataset(TyreDegradationCompound.HARD))

    assert len(result.estimates) == 3

    assert {estimate.compound for estimate in result.estimates} == DRY_TYRE_COMPOUNDS


def test_provenance_and_determinism():
    dataset = compound_dataset(TyreDegradationCompound.MEDIUM)

    fingerprint = dataset.fingerprint

    model = TyreCompoundModel()

    first = model.fit(dataset)
    second = model.fit(dataset)

    assert first == second

    assert first.fingerprint() == second.fingerprint()

    assert first.adjusted_dataset_fingerprint == fingerprint

    assert dataset.fingerprint == fingerprint


def test_deployment_not_authorized():
    result = TyreCompoundModel().fit(compound_dataset(TyreDegradationCompound.HARD))

    payload = result.payload()

    assert payload["historically_validated"] is False
    assert payload["deployment_authorized"] is False


def test_invalid_fallback_configuration():
    with pytest.raises(TyreDegradationError):
        TyreCompoundFitConfig(allow_pooled_fallback=1)


def test_configuration_fingerprint():
    first = TyreCompoundFitConfig()

    second = TyreCompoundFitConfig(allow_pooled_fallback=False)

    assert first.fingerprint() != second.fingerprint()


def test_insufficient_compound_evidence():
    dataset = compound_dataset(TyreDegradationCompound.HARD)

    mixed = replace(
        dataset,
        observations=tuple(
            replace(
                row,
                observation=replace(
                    row.observation,
                    compound=(
                        TyreDegradationCompound.SOFT
                        if row.observation.identity.round_number == 1
                        else TyreDegradationCompound.HARD
                    ),
                ),
            )
            for row in dataset.observations
        ),
    )

    result = TyreCompoundModel().fit(mixed)

    soft = result.estimate_for(TyreDegradationCompound.SOFT)

    hard = result.estimate_for(TyreDegradationCompound.HARD)

    assert soft.training_races == 1
    assert hard.training_races == 2

    assert soft.status == TyreCompoundFitStatus.POOLED_FALLBACK

    assert hard.status == TyreCompoundFitStatus.POOLED_FALLBACK
