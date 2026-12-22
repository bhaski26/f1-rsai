"""Shared tyre-model provenance and eligibility safeguards."""

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    validate_digest,
    validate_finite_number,
)


def require_matching_reference_age(
    baseline_reference_age_laps: float,
    scenario_reference_age_laps: float,
) -> None:
    validate_finite_number(
        "baseline_reference_age_laps",
        baseline_reference_age_laps,
        minimum=1.0,
    )

    validate_finite_number(
        "scenario_reference_age_laps",
        scenario_reference_age_laps,
        minimum=1.0,
    )

    if baseline_reference_age_laps != scenario_reference_age_laps:
        raise TyreDegradationError("Tyre comparison requires matching reference ages.")


def require_matching_training_dataset(
    expected_fingerprint: str,
    actual_fingerprint: str,
) -> None:
    validate_digest(
        "expected_training_dataset_fingerprint",
        expected_fingerprint,
    )

    validate_digest(
        "actual_training_dataset_fingerprint",
        actual_fingerprint,
    )

    if expected_fingerprint != actual_fingerprint:
        raise TyreDegradationError("Tyre training dataset provenance mismatch.")


def circuit_effect_eligible(circuit_id: str) -> bool:
    """Unresolved race identifiers cannot establish circuit effects."""

    if not isinstance(circuit_id, str):
        raise TyreDegradationError("Invalid circuit identifier.")

    if not circuit_id.strip():
        raise TyreDegradationError("Empty circuit identifier.")

    return not circuit_id.strip().lower().startswith("unresolved_race:")
