"""Synthetic matched-compound observations for regression testing."""

from dataclasses import replace

from test_tyre_compound_nonlinear_model import (
    make_mixed_dataset,
)

from f1_rsai.modeling.tyre_context_contract import (
    TyreContextConfig,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
)

HARD = TyreDegradationCompound.HARD
MEDIUM = TyreDegradationCompound.MEDIUM
SOFT = TyreDegradationCompound.SOFT


def make_offset_dataset(
    *,
    races=5,
    medium_offset=-0.6,
    soft_offset=-1.2,
    fuel_adjustment=False,
):
    dataset = make_mixed_dataset(
        compounds=(HARD, MEDIUM, SOFT),
        races=races,
        laps=22,
    )

    config = TyreContextConfig(
        enable_fuel_adjustment=fuel_adjustment,
        enable_track_adjustment=False,
    )

    offsets = {
        HARD: 0.0,
        MEDIUM: medium_offset,
        SOFT: soft_offset,
    }

    shifts = {
        HARD: 0,
        MEDIUM: 25,
        SOFT: 50,
    }

    stints = {
        HARD: 1,
        MEDIUM: 2,
        SOFT: 3,
    }

    rows = []

    for row in dataset.observations:
        observation = row.observation

        driver = observation.identity.driver_id[-1]

        shift = shifts[observation.compound]

        identity = replace(
            observation.identity,
            driver_id=f"D{driver}",
            stint_number=stints[observation.compound],
        )

        fuel = -config.fuel_effect_seconds_per_lap * shift if fuel_adjustment else 0.0

        adjustment = offsets[observation.compound] + fuel

        updated_observation = replace(
            observation,
            identity=identity,
            race_lap=observation.race_lap + shift,
            reference_race_lap=observation.reference_race_lap + shift,
            lap_time_seconds=(observation.lap_time_seconds + adjustment),
            reference_lap_time_seconds=(observation.reference_lap_time_seconds + adjustment),
            completed_at_seconds=(observation.completed_at_seconds + shift * 100.0),
            reference_completed_at_seconds=(
                observation.reference_completed_at_seconds + shift * 100.0
            ),
        )

        rows.append(
            replace(
                row,
                observation=updated_observation,
                configuration_fingerprint=config.fingerprint,
            )
        )

    result = replace(
        dataset,
        configuration_fingerprint=config.fingerprint,
        observations=tuple(
            sorted(
                rows,
                key=lambda row: row.row_key,
            )
        ),
    )

    return result, config
