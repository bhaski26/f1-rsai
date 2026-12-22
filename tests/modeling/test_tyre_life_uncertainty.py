import pytest
from test_tyre_life_estimator import (
    estimate,
    linear_curve,
)
from test_tyre_uncertainty import (
    HARD,
    MODEL_DIGEST,
    SOFT,
    make_calibration_dataset,
    make_configuration,
)

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_life_uncertainty import (
    competitive_life_sensitivity,
)
from f1_rsai.modeling.tyre_uncertainty_calibration import (
    TyreUncertaintyCalibrator,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreUncertaintyStatus,
)


def make_calibration(radius=0.2, races=10):
    return TyreUncertaintyCalibrator(make_configuration()).fit(
        make_calibration_dataset(
            radius=radius,
            races=races,
        )
    )


def sensitivity(
    *,
    radius=0.2,
    life=None,
    compound=HARD,
):
    return competitive_life_sensitivity(
        life or estimate(),
        make_calibration(radius),
        compound,
        model_fingerprint=MODEL_DIGEST,
    )


def test_conservative_life_shortens():
    result = sensitivity()

    assert result.nominal_competitive_laps == 19
    assert result.conservative_competitive_laps == 15

    assert not result.conservative_censored


def test_optimistic_life_is_censored():
    result = sensitivity()

    assert result.optimistic_competitive_laps == 20
    assert result.optimistic_censored

    assert result.evaluated_forecast_laps == 20


def test_zero_radius_preserves_nominal_life():
    result = sensitivity(radius=0.0)

    assert result.conservative_competitive_laps == 19
    assert result.optimistic_competitive_laps == 19

    assert not result.conservative_censored
    assert not result.optimistic_censored


def test_larger_radius_cannot_extend_conservative_life():
    smaller = sensitivity(radius=0.1)
    larger = sensitivity(radius=0.4)

    assert smaller.conservative_competitive_laps is not None
    assert larger.conservative_competitive_laps is not None

    assert larger.conservative_competitive_laps <= smaller.conservative_competitive_laps


def test_large_radius_can_exhaust_current_budget():
    result = sensitivity(radius=5.0)

    assert result.conservative_competitive_laps == 0
    assert not result.conservative_censored


def test_censored_nominal_forecast():
    result = sensitivity(
        life=estimate(
            maximum_age=15,
        ),
    )

    assert result.nominal_competitive_laps == 5
    assert result.conservative_competitive_laps == 5
    assert result.optimistic_competitive_laps == 5

    assert result.conservative_censored
    assert result.optimistic_censored


def test_marginal_constraint_remains_deterministic():
    result = sensitivity(
        life=estimate(
            linear_curve(0.4),
        ),
    )

    assert result.nominal_competitive_laps == 0
    assert result.conservative_competitive_laps == 0
    assert result.optimistic_competitive_laps == 0


def test_insufficient_calibration():
    result = competitive_life_sensitivity(
        estimate(),
        make_calibration(races=1),
        HARD,
        model_fingerprint=MODEL_DIGEST,
    )

    assert result.status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE

    assert result.conservative_competitive_laps is None
    assert result.optimistic_competitive_laps is None


def test_insufficient_forecast_domain():
    result = sensitivity(
        life=estimate(
            maximum_age=9,
        ),
    )

    assert result.status == TyreUncertaintyStatus.INSUFFICIENT_EVIDENCE

    assert result.radius_seconds is None


def test_pooled_fallback_propagated():
    result = sensitivity(compound=SOFT)

    assert result.status == TyreUncertaintyStatus.POOLED_FALLBACK


def test_model_fingerprint_mismatch():
    with pytest.raises(
        TyreDegradationError,
        match="does not match",
    ):
        competitive_life_sensitivity(
            estimate(),
            make_calibration(),
            HARD,
            model_fingerprint="c" * 64,
        )


def test_life_estimate_provenance():
    life = estimate()

    result = sensitivity(life=life)

    assert result.life_estimate_fingerprint == life.fingerprint()


def test_deterministic_life_sensitivity():
    first = sensitivity()
    second = sensitivity()

    assert first == second
    assert first.fingerprint() == second.fingerprint()


def test_no_unsupported_life_coverage_claim():
    payload = sensitivity().payload()

    assert payload["marginal_rate_uncertainty_estimated"] is False
    assert payload["remaining_life_coverage_calibrated"] is False
    assert payload["physical_tyre_life_established"] is False
    assert payload["deployment_authorized"] is False
