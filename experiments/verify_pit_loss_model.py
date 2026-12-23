"""Offline verification of condition-aware pit-lane time loss."""

from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
    PitLossEvidence,
    PitLossRequest,
)
from f1_rsai.modeling.pit_loss_fitting import (
    PitLossDataset,
    PitLossFitter,
    PitLossObservation,
)
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
)

GREEN = PitTrackCondition.GREEN
YELLOW = PitTrackCondition.YELLOW
SC = PitTrackCondition.SAFETY_CAR
VSC = PitTrackCondition.VIRTUAL_SAFETY_CAR


def components(reference: float) -> PitLossComponents:
    return PitLossComponents(
        transit_seconds=30.0,
        stationary_seconds=2.5,
        delay_seconds=0.5,
        reference_seconds=reference,
    )


def main() -> int:
    print("=" * 72)
    print("F1-RSAI PHASE 6.2 - PIT-LANE TIME-LOSS MODEL")
    print("=" * 72)

    print("Evidence: assumed demonstration profiles")
    print("Circuit identifier: suzuka")
    print("Values are illustrative, not measured circuit timings.")

    profile = PitLossCircuitProfile(
        circuit_id="suzuka",
        profiles=(
            PitLossConditionProfile(
                GREEN,
                components(12.0),
                1.0,
            ),
            PitLossConditionProfile(
                YELLOW,
                components(16.0),
                1.5,
            ),
            PitLossConditionProfile(
                SC,
                components(22.0),
                2.0,
            ),
            PitLossConditionProfile(
                VSC,
                components(19.0),
                1.5,
            ),
        ),
    )

    model = PitLossModel(profile)

    expected = {
        GREEN: 21.0,
        YELLOW: 17.0,
        SC: 11.0,
        VSC: 14.0,
    }

    passed = 0

    for condition, loss in expected.items():
        request = PitLossRequest(
            circuit_id="suzuka",
            race_lap=30,
            condition=condition,
        )

        result = model.predict(request)

        print()
        print(condition.value.upper())
        print("-" * 72)
        print(f"Gross pit time: {result.gross_seconds:.3f}s")
        print(f"Reference time: " f"{result.components.reference_seconds:.3f}s")
        print(f"Net pit loss: {result.loss_seconds:.3f}s")
        print(
            f"Sensitivity bounds: "
            f"{result.lower_loss_seconds:.3f}s to "
            f"{result.upper_loss_seconds:.3f}s"
        )

        assert result.loss_seconds == loss
        passed += 1

        assert result.lower_loss_seconds <= result.loss_seconds <= result.upper_loss_seconds
        passed += 1

        assert result.fingerprint() == (model.predict(request).fingerprint())
        passed += 1

        assert not result.deployment_authorized
        passed += 1

    delayed = model.predict(
        PitLossRequest(
            circuit_id="suzuka",
            race_lap=30,
            condition=GREEN,
            additional_delay_seconds=5.0,
        )
    )

    assert delayed.loss_seconds == 26.0
    passed += 1

    print()
    print(f"Delayed green-flag pit loss: {delayed.loss_seconds:.3f}s")

    observations = tuple(
        PitLossObservation(
            season=2024,
            round_number=round_number,
            circuit_id="suzuka",
            driver_id=f"D{index:02d}",
            race_lap=lap,
            condition=condition,
            components=components(reference),
        )
        for round_number in range(1, 4)
        for index in range(4)
        for condition, reference, lap in (
            (GREEN, 12.0, 20),
            (SC, 22.0, 35),
        )
    )

    dataset = PitLossDataset(
        observations=observations,
        evidence=PitLossEvidence.SYNTHETIC,
    )

    fitted = PitLossFitter().fit(
        dataset,
        circuit_id="suzuka",
    )

    fitted_model = PitLossModel(fitted.circuit_profile)

    print()
    print("SYNTHETIC EMPIRICAL FITTING")
    print("-" * 72)
    print(f"Observations: {len(observations)}")
    print(f"Dataset fingerprint: {dataset.fingerprint()}")
    print(f"Fitting fingerprint: {fitted.fingerprint()}")

    for summary in fitted.summaries:
        print(
            f"{summary.condition.value}: "
            f"races={summary.race_count}, "
            f"observations={summary.observation_count}, "
            f"fitted={summary.fitted}"
        )

    for condition in (GREEN, SC):
        result = fitted_model.predict(
            PitLossRequest(
                circuit_id="suzuka",
                race_lap=30,
                condition=condition,
            )
        )

        assert result.loss_seconds == expected[condition]
        passed += 1

        assert result.uncertainty_radius_seconds == 0.5
        passed += 1

        assert fitted.summary_for(condition).race_count == 3
        passed += 1

    assert not fitted.summary_for(VSC).fitted
    passed += 1

    assert not fitted.summary_for(YELLOW).fitted
    passed += 1

    assert fitted.circuit_profile.source_fingerprint == dataset.fingerprint()
    passed += 1

    assert not fitted.deployment_authorized
    passed += 1

    print()
    print("=" * 72)
    print(f"VERIFICATION: {passed}/27 CHECKS PASSED")
    print("Historical pit-loss validation: NOT ESTABLISHED")
    print("Uncertainty coverage calibration: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
