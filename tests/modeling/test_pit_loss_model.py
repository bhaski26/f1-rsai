"""Pit-loss contracts, estimation, fitting and provenance tests."""

from dataclasses import replace

import pytest

from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
    PitLossConfig,
    PitLossError,
    PitLossEvidence,
    PitLossRequest,
)
from f1_rsai.modeling.pit_loss_fitting import (
    PitLossDataset,
    PitLossFitConfig,
    PitLossFitter,
    PitLossObservation,
)
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)

GREEN = PitTrackCondition.GREEN
YELLOW = PitTrackCondition.YELLOW
SC = PitTrackCondition.SAFETY_CAR
VSC = PitTrackCondition.VIRTUAL_SAFETY_CAR


def make_components(reference=12.0):
    return PitLossComponents(
        transit_seconds=30.0,
        stationary_seconds=2.5,
        delay_seconds=0.5,
        reference_seconds=reference,
    )


def make_profile():
    return PitLossCircuitProfile(
        circuit_id="suzuka",
        profiles=(
            PitLossConditionProfile(
                GREEN,
                make_components(12.0),
                1.0,
            ),
            PitLossConditionProfile(
                YELLOW,
                make_components(16.0),
                1.5,
            ),
            PitLossConditionProfile(
                SC,
                make_components(22.0),
                2.0,
            ),
            PitLossConditionProfile(
                VSC,
                make_components(19.0),
                1.5,
            ),
        ),
    )


def make_request(condition=GREEN, delay=0.0):
    return PitLossRequest(
        circuit_id="suzuka",
        race_lap=30,
        condition=condition,
        additional_delay_seconds=delay,
    )


def make_dataset(races=3, observations_per_race=4):
    observations = []

    for round_number in range(1, races + 1):
        for index in range(observations_per_race):
            for condition, reference, lap in (
                (GREEN, 12.0, 20),
                (SC, 22.0, 35),
            ):
                observations.append(
                    PitLossObservation(
                        season=2024,
                        round_number=round_number,
                        circuit_id="suzuka",
                        driver_id=f"D{index:02d}",
                        race_lap=lap,
                        condition=condition,
                        components=make_components(reference),
                    )
                )

    return PitLossDataset(
        observations=tuple(observations),
        evidence=PitLossEvidence.SYNTHETIC,
    )


def test_gross_time():
    assert make_components().gross_seconds == 33.0


def test_net_loss():
    assert make_components().net_loss_seconds == 21.0


@pytest.mark.parametrize(
    "field",
    [
        "transit_seconds",
        "stationary_seconds",
        "delay_seconds",
        "reference_seconds",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf"), True],
)
def test_invalid_components(field, value):
    with pytest.raises(TyreDegradationError):
        replace(make_components(), **{field: value})


@pytest.mark.parametrize(
    "field",
    ["transit_seconds", "reference_seconds"],
)
def test_positive_traversal_required(field):
    with pytest.raises(PitLossError):
        replace(make_components(), **{field: 0.0})


@pytest.mark.parametrize(
    "condition",
    [
        PitTrackCondition.RED,
        PitTrackCondition.UNKNOWN,
        "green",
    ],
)
def test_unsupported_conditions(condition):
    with pytest.raises(PitLossError):
        make_request(condition)


@pytest.mark.parametrize("lap", [0, -1, 1.5, True])
def test_invalid_request_lap(lap):
    with pytest.raises(TyreDegradationError):
        replace(make_request(), race_lap=lap)


@pytest.mark.parametrize(
    "delay",
    [-1.0, float("nan"), float("inf"), True],
)
def test_invalid_additional_delay(delay):
    with pytest.raises(TyreDegradationError):
        make_request(delay=delay)


def test_duplicate_condition_profiles():
    profile = make_profile()

    with pytest.raises(PitLossError):
        replace(
            profile,
            profiles=(
                profile.profiles[0],
                profile.profiles[0],
            ),
        )


def test_green_profile_required():
    profile = make_profile()

    with pytest.raises(PitLossError):
        replace(profile, profiles=profile.profiles[1:])


def test_missing_condition_rejected():
    profile = make_profile()

    profile = replace(
        profile,
        profiles=(profile.profiles[0],),
    )

    with pytest.raises(PitLossError):
        PitLossModel(profile).predict(make_request(SC))


def test_profile_fingerprint_order_independent():
    profile = make_profile()

    changed = replace(
        profile,
        profiles=tuple(reversed(profile.profiles)),
    )

    assert profile.fingerprint() == changed.fingerprint()


def test_empirical_profile_requires_source():
    with pytest.raises(PitLossError):
        replace(
            make_profile(),
            evidence=PitLossEvidence.SYNTHETIC,
        )


def test_invalid_source_digest():
    with pytest.raises(TyreDegradationError):
        replace(
            make_profile(),
            source_fingerprint="invalid",
        )


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        (GREEN, 21.0),
        (YELLOW, 17.0),
        (SC, 11.0),
        (VSC, 14.0),
    ],
)
def test_condition_specific_loss(condition, expected):
    model = PitLossModel(make_profile())

    result = model.predict(make_request(condition))

    assert result.loss_seconds == pytest.approx(expected)


def test_green_bounds():
    result = PitLossModel(make_profile()).predict(make_request())

    assert result.lower_loss_seconds == 20.0
    assert result.upper_loss_seconds == 22.0


def test_safety_car_bounds():
    result = PitLossModel(make_profile()).predict(make_request(SC))

    assert result.lower_loss_seconds == 9.0
    assert result.upper_loss_seconds == 13.0


def test_additional_delay_counted_once():
    result = PitLossModel(make_profile()).predict(make_request(delay=5.0))

    assert result.components.delay_seconds == 5.5
    assert result.gross_seconds == 38.0
    assert result.loss_seconds == 26.0
    assert result.lower_loss_seconds == 25.0
    assert result.upper_loss_seconds == 27.0


def test_circuit_mismatch():
    model = PitLossModel(make_profile())

    with pytest.raises(PitLossError):
        model.predict(
            replace(
                make_request(),
                circuit_id="monza",
            )
        )


def test_maximum_additional_delay():
    model = PitLossModel(make_profile())

    with pytest.raises(PitLossError):
        model.predict(make_request(delay=121.0))


def test_maximum_gross_time():
    model = PitLossModel(
        make_profile(),
        PitLossConfig(maximum_gross_seconds=30.0),
    )

    with pytest.raises(PitLossError):
        model.predict(make_request())


def test_maximum_net_loss():
    model = PitLossModel(
        make_profile(),
        PitLossConfig(
            maximum_absolute_loss_seconds=20.0,
        ),
    )

    with pytest.raises(PitLossError):
        model.predict(make_request())


def test_sensitivity_domain_limit():
    model = PitLossModel(
        make_profile(),
        PitLossConfig(
            maximum_absolute_loss_seconds=21.0,
        ),
    )

    with pytest.raises(PitLossError):
        model.predict(make_request())


def test_negative_net_loss_preserved():
    profile = PitLossCircuitProfile(
        circuit_id="suzuka",
        profiles=(
            PitLossConditionProfile(
                GREEN,
                make_components(12.0),
                1.0,
            ),
            PitLossConditionProfile(
                SC,
                make_components(35.0),
                1.0,
            ),
        ),
    )

    result = PitLossModel(profile).predict(make_request(SC))

    assert result.loss_seconds == -2.0
    assert result.net_time_gain
    assert result.lower_loss_seconds == -3.0
    assert result.upper_loss_seconds == -1.0


def test_zero_net_loss():
    profile = PitLossCircuitProfile(
        circuit_id="suzuka",
        profiles=(
            PitLossConditionProfile(
                GREEN,
                make_components(33.0),
                0.0,
            ),
        ),
    )

    result = PitLossModel(profile).predict(make_request())

    assert result.loss_seconds == 0.0
    assert not result.net_time_gain


def test_tampered_components():
    result = PitLossModel(make_profile()).predict(make_request())

    with pytest.raises(PitLossError):
        replace(
            result,
            components=make_components(13.0),
        )


def test_tampered_bounds():
    result = PitLossModel(make_profile()).predict(make_request())

    with pytest.raises(PitLossError):
        replace(result, lower_loss_seconds=0.0)


def test_prediction_fingerprint_deterministic():
    model = PitLossModel(make_profile())

    first = model.predict(make_request())
    second = model.predict(make_request())

    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64


def test_prediction_fingerprint_changes():
    model = PitLossModel(make_profile())

    first = model.predict(make_request())
    second = model.predict(make_request(SC))

    assert first.fingerprint() != second.fingerprint()


def test_batch_prediction():
    model = PitLossModel(make_profile())

    results = model.predict_many(
        (
            make_request(GREEN),
            make_request(SC),
            make_request(VSC),
        )
    )

    assert tuple(result.loss_seconds for result in results) == (21.0, 11.0, 14.0)


def test_empty_batch():
    assert PitLossModel(make_profile()).predict_many(()) == ()


def test_invalid_batch_type():
    with pytest.raises(PitLossError):
        PitLossModel(make_profile()).predict_many([make_request()])


def test_evidence_restrictions():
    result = PitLossModel(make_profile()).predict(make_request())

    assert result.payload()["coverage_calibrated"] is False
    assert result.payload()["historically_validated"] is False
    assert not result.deployment_authorized


def test_dataset_fingerprint_order_independent():
    dataset = make_dataset()

    changed = replace(
        dataset,
        observations=tuple(reversed(dataset.observations)),
    )

    assert dataset.fingerprint() == changed.fingerprint()


def test_duplicate_observation():
    dataset = make_dataset()

    with pytest.raises(PitLossError):
        replace(
            dataset,
            observations=(
                *dataset.observations,
                dataset.observations[0],
            ),
        )


def test_empty_dataset():
    with pytest.raises(PitLossError):
        PitLossDataset(
            (),
            PitLossEvidence.SYNTHETIC,
        )


def test_assumed_observational_evidence_rejected():
    with pytest.raises(PitLossError):
        replace(
            make_dataset(),
            evidence=PitLossEvidence.ASSUMED,
        )


def test_conflicting_circuit_identity():
    dataset = make_dataset()

    rows = (
        replace(
            dataset.observations[0],
            circuit_id="monza",
        ),
        *dataset.observations[1:],
    )

    with pytest.raises(PitLossError):
        replace(dataset, observations=rows)


def test_fit_green_and_safety_car():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    model = PitLossModel(result.circuit_profile)

    assert model.predict(make_request()).loss_seconds == 21.0
    assert model.predict(make_request(SC)).loss_seconds == 11.0


def test_fit_evidence_counts():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    summary = result.summary_for(GREEN)

    assert summary.race_count == 3
    assert summary.observation_count == 12
    assert summary.fitted


def test_missing_condition_summary():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    summary = result.summary_for(VSC)

    assert summary.race_count == 0
    assert summary.observation_count == 0
    assert not summary.fitted

    with pytest.raises(PitLossError):
        result.circuit_profile.profile_for(VSC)


def test_insufficient_races():
    with pytest.raises(
        PitLossError,
        match="Insufficient green-flag",
    ):
        PitLossFitter().fit(
            make_dataset(races=2),
            circuit_id="suzuka",
        )


def test_insufficient_observations():
    with pytest.raises(PitLossError):
        PitLossFitter().fit(
            make_dataset(
                races=3,
                observations_per_race=2,
            ),
            circuit_id="suzuka",
        )


def test_unknown_circuit_fit():
    with pytest.raises(PitLossError):
        PitLossFitter().fit(
            make_dataset(),
            circuit_id="monza",
        )


def test_fit_minimum_radius():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    profile = result.circuit_profile.profile_for(GREEN)

    assert profile.uncertainty_radius_seconds == 0.5


def test_fit_configured_radius():
    result = PitLossFitter(PitLossFitConfig(minimum_radius_seconds=2.0)).fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    assert result.circuit_profile.profile_for(GREEN).uncertainty_radius_seconds == 2.0


def test_race_balanced_fitting():
    dataset = make_dataset()

    rows = list(dataset.observations)

    for index in range(100):
        rows.append(
            PitLossObservation(
                season=2024,
                round_number=1,
                circuit_id="suzuka",
                driver_id=f"EXTRA{index}",
                race_lap=20,
                condition=GREEN,
                components=replace(
                    make_components(),
                    stationary_seconds=50.0,
                ),
            )
        )

    changed = replace(
        dataset,
        observations=tuple(rows),
    )

    result = PitLossFitter().fit(
        changed,
        circuit_id="suzuka",
    )

    assert result.circuit_profile.profile_for(GREEN).components.net_loss_seconds == 21.0


def test_nonzero_empirical_sensitivity():
    dataset = make_dataset()

    rows = tuple(
        replace(
            row,
            components=replace(
                row.components,
                stationary_seconds=(row.components.stationary_seconds + row.round_number),
            ),
        )
        for row in dataset.observations
    )

    result = PitLossFitter().fit(
        replace(dataset, observations=rows),
        circuit_id="suzuka",
    )

    profile = result.circuit_profile.profile_for(GREEN)

    assert profile.components.net_loss_seconds == 23.0
    assert profile.uncertainty_radius_seconds == 3.0


def test_fit_source_provenance():
    dataset = make_dataset()

    result = PitLossFitter().fit(
        dataset,
        circuit_id="suzuka",
    )

    assert result.circuit_profile.source_fingerprint == dataset.fingerprint()


def test_tampered_fit_source():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    with pytest.raises(PitLossError):
        replace(
            result,
            circuit_profile=replace(
                result.circuit_profile,
                source_fingerprint="a" * 64,
            ),
        )


def test_tampered_fitted_profile():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    first = result.circuit_profile.profiles[0]

    changed = replace(
        first,
        uncertainty_radius_seconds=99.0,
    )

    with pytest.raises(PitLossError):
        replace(
            result,
            circuit_profile=replace(
                result.circuit_profile,
                profiles=(
                    changed,
                    *result.circuit_profile.profiles[1:],
                ),
            ),
        )


def test_tampered_fit_summary():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    with pytest.raises(PitLossError):
        replace(result, summaries=())


def test_fit_deterministic():
    dataset = make_dataset()

    fitter = PitLossFitter()

    first = fitter.fit(
        dataset,
        circuit_id="suzuka",
    )

    second = fitter.fit(
        replace(
            dataset,
            observations=tuple(reversed(dataset.observations)),
        ),
        circuit_id="suzuka",
    )

    assert first.fingerprint() == second.fingerprint()


def test_fitted_evidence_restrictions():
    result = PitLossFitter().fit(
        make_dataset(),
        circuit_id="suzuka",
    )

    assert not result.deployment_authorized
    assert result.payload()["coverage_calibrated"] is False
    assert result.payload()["historically_validated"] is False
