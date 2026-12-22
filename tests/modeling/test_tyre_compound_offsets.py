from dataclasses import replace

import pytest
from tyre_offset_fixtures import (
    HARD,
    MEDIUM,
    SOFT,
    make_offset_dataset,
)

from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetConfig,
    TyreCompoundOffsetStatus,
)
from f1_rsai.modeling.tyre_compound_offset_model import (
    TyreCompoundOffsetModel,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
)


def make_model(context, **kwargs):
    values = {
        "maximum_race_lap_distance": 60,
        "minimum_matched_races": 3,
        "minimum_matched_drivers": 2,
        "minimum_matched_pairs": 6,
    }

    values.update(kwargs)

    return TyreCompoundOffsetModel(
        TyreCompoundOffsetConfig(**values),
        context_config=context,
    )


@pytest.fixture(scope="module")
def dataset_and_context():
    return make_offset_dataset()


@pytest.fixture(scope="module")
def fitted(dataset_and_context):
    dataset, context = dataset_and_context

    return make_model(context).fit(dataset)


def test_reference_offset(fitted):
    estimate = fitted.estimate_for(HARD)

    assert estimate.offset_seconds == 0.0
    assert estimate.status == TyreCompoundOffsetStatus.REFERENCE


@pytest.mark.parametrize("compound", [MEDIUM, SOFT])
def test_matched_evidence(fitted, compound):
    estimate = fitted.estimate_for(compound)

    assert estimate.status == TyreCompoundOffsetStatus.ESTIMATED
    assert estimate.matched_races == 5
    assert estimate.matched_drivers == 2
    assert estimate.matched_pairs == 10


def test_medium_faster_than_hard(fitted):
    assert fitted.difference(HARD, MEDIUM) < 0.0


def test_soft_faster_than_medium(fitted):
    assert fitted.difference(MEDIUM, SOFT) < 0.0


@pytest.mark.parametrize("compound", [HARD, MEDIUM, SOFT])
def test_same_compound_zero(fitted, compound):
    assert fitted.difference(compound, compound) == 0.0


def test_offset_antisymmetry(fitted):
    assert fitted.difference(HARD, SOFT) == pytest.approx(-fitted.difference(SOFT, HARD))


def test_offset_transitivity(fitted):
    assert fitted.difference(HARD, SOFT) == pytest.approx(
        fitted.difference(HARD, MEDIUM) + fitted.difference(MEDIUM, SOFT)
    )


def test_matched_race_driver_age(dataset_and_context):
    dataset, context = dataset_and_context

    pairs = make_model(context).match(dataset, MEDIUM)

    for pair in pairs:
        baseline = pair.baseline.observation
        scenario = pair.scenario.observation

        assert baseline.identity.race_key == scenario.identity.race_key
        assert baseline.identity.driver_id == scenario.identity.driver_id
        assert baseline.tyre_age_laps == scenario.tyre_age_laps == 5


def test_no_duplicate_pairing(dataset_and_context):
    dataset, context = dataset_and_context

    pairs = make_model(context).match(dataset, SOFT)

    assert len({pair.baseline.row_key for pair in pairs}) == len(pairs)

    assert len({pair.scenario.row_key for pair in pairs}) == len(pairs)


def test_fuel_adjustment_recovers_comparison():
    plain, plain_context = make_offset_dataset(
        fuel_adjustment=False,
    )

    adjusted, adjusted_context = make_offset_dataset(
        fuel_adjustment=True,
    )

    first = make_model(plain_context).fit(plain)
    second = make_model(adjusted_context).fit(adjusted)

    for compound in (MEDIUM, SOFT):
        assert first.difference(HARD, compound) == pytest.approx(second.difference(HARD, compound))


def test_insufficient_races():
    dataset, context = make_offset_dataset(races=1)

    result = make_model(context).fit(dataset)

    assert result.estimate_for(MEDIUM).offset_seconds is None

    with pytest.raises(
        TyreDegradationError,
        match="insufficient",
    ):
        result.difference(HARD, MEDIUM)


def test_insufficient_drivers(dataset_and_context):
    dataset, context = dataset_and_context

    result = make_model(
        context,
        minimum_matched_drivers=3,
    ).fit(dataset)

    assert result.estimate_for(SOFT).offset_seconds is None


def test_insufficient_pairs(dataset_and_context):
    dataset, context = dataset_and_context

    result = make_model(
        context,
        minimum_matched_pairs=11,
    ).fit(dataset)

    assert result.estimate_for(MEDIUM).offset_seconds is None


def test_matching_distance(dataset_and_context):
    dataset, context = dataset_and_context

    result = make_model(
        context,
        maximum_race_lap_distance=5,
    ).fit(dataset)

    assert result.estimate_for(MEDIUM).matched_pairs == 0
    assert result.estimate_for(SOFT).matched_pairs == 0


def test_unsupported_reference_age(dataset_and_context):
    dataset, context = dataset_and_context

    result = make_model(
        context,
        reference_age_laps=80,
    ).fit(dataset)

    assert result.estimate_for(MEDIUM).offset_seconds is None


def test_offset_limit(dataset_and_context):
    dataset, context = dataset_and_context

    result = make_model(
        context,
        maximum_absolute_offset_seconds=0.001,
    ).fit(dataset)

    assert result.estimate_for(SOFT).offset_seconds is None


def test_context_mismatch(dataset_and_context):
    dataset, _ = dataset_and_context

    with pytest.raises(
        TyreDegradationError,
        match="context configuration mismatch",
    ):
        TyreCompoundOffsetModel().fit(dataset)


def test_determinism(dataset_and_context):
    dataset, context = dataset_and_context

    model = make_model(context)

    first = model.fit(dataset)
    second = model.fit(dataset)

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_dataset_provenance(fitted, dataset_and_context):
    dataset, _ = dataset_and_context

    assert fitted.adjusted_dataset_fingerprint == dataset.fingerprint


def test_unsupported_compound(fitted):
    with pytest.raises(TyreDegradationError):
        fitted.estimate_for(TyreDegradationCompound.WET)


def test_missing_inventory(fitted):
    with pytest.raises(TyreDegradationError):
        replace(
            fitted,
            estimates=fitted.estimates[:-1],
        )


def test_fabricated_reference_offset(fitted):
    with pytest.raises(TyreDegradationError):
        replace(
            fitted.estimate_for(HARD),
            offset_seconds=1.0,
        )


def test_invalid_reference_compound():
    with pytest.raises(TyreDegradationError):
        TyreCompoundOffsetConfig(
            reference_compound=TyreDegradationCompound.WET,
        )


@pytest.mark.parametrize(
    "field",
    [
        "reference_age_laps",
        "maximum_race_lap_distance",
        "minimum_matched_races",
        "minimum_matched_drivers",
        "minimum_matched_pairs",
    ],
)
def test_invalid_configuration(field):
    with pytest.raises(TyreDegradationError):
        TyreCompoundOffsetConfig(**{field: 0})


def test_no_unsupported_claims(fitted):
    payload = fitted.payload()

    assert payload["historically_validated"] is False
    assert payload["causal_compound_effect_established"] is False
    assert payload["deployment_authorized"] is False
