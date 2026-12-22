from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

from f1_rsai.data.canonical_race_quality import (
    is_clean_timed_lap,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
    canonical_race_fingerprint,
)
from f1_rsai.modeling.tyre_stint_contract import (
    TyreStintExtractionConfig,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

COLLECTION_DIGEST = "3197740bc086703683c580a4dfae23fac" "d7c34a1e0ec989638202e9058b548de"

SNAPSHOT_DIGEST = "b593d2f159450f21c38324b1fca725691" "0ccdbb53fe83e12c4f35bd3626eb9de"


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    store = CanonicalRaceStore(root / "data/processed/fastf1/canonical")

    source = store.load(CANONICAL_DIGEST)

    config = TyreStintExtractionConfig()

    extractor = TyreStintExtractor(config)

    result = extractor.extract(source)
    repeated = extractor.extract(source)

    observations = tuple(
        observation for stint in result.stints for observation in stint.observations
    )

    canonical_laps = {(lap.driver_id, lap.lap_number): lap for lap in source.laps}

    retained_keys = {
        (
            observation.identity.driver_id,
            observation.lap_number,
        )
        for observation in observations
    }

    excluded_keys = {
        (
            exclusion.driver_id,
            exclusion.lap_number,
        )
        for exclusion in result.excluded_laps
    }

    checks = {
        "pinned canonical fingerprint": (canonical_race_fingerprint(source) == CANONICAL_DIGEST),
        "source collection fingerprint": (result.source_dataset_fingerprint == COLLECTION_DIGEST),
        "source lap inventory": (result.source_lap_count == 907),
        "source stint inventory": (result.source_stint_count == 74),
        "source driver inventory": (source.driver_count == 20),
        "nonempty retained stint inventory": (result.stint_count > 0),
        "nonempty eligible lap inventory": (result.eligible_lap_count > 0),
        "complete lap accounting": (result.eligible_lap_count + len(result.excluded_laps) == 907),
        "complete stint accounting": (result.stint_count + len(result.excluded_stints) == 74),
        "retained and excluded laps disjoint": (retained_keys.isdisjoint(excluded_keys)),
        "exact source lap identity coverage": (
            retained_keys | excluded_keys == set(canonical_laps)
        ),
        "clean timing observations": all(
            is_clean_timed_lap(observation.lap) for observation in observations
        ),
        "green track observations": all(
            observation.lap.track_status == "1" for observation in observations
        ),
        "known tyre ages": all(
            observation.lap.tyre_age_laps is not None for observation in observations
        ),
        "opening race lap excluded": all(
            observation.lap_number > 1 for observation in observations
        ),
        "minimum eligible stint length": all(
            stint.eligible_lap_count >= config.minimum_eligible_laps for stint in result.stints
        ),
        "eligible compounds": all(
            stint.compound in config.eligible_compounds for stint in result.stints
        ),
        "absolute tyre age progression": all(
            current.tyre_age_laps - previous.tyre_age_laps
            == current.lap_number - previous.lap_number
            for stint in result.stints
            for previous, current in pairwise(stint.observations)
        ),
        "original canonical observations preserved": all(
            observation.lap
            == canonical_laps[
                (
                    observation.identity.driver_id,
                    observation.lap_number,
                )
            ]
            for observation in observations
        ),
        "snapshot provenance preserved": all(
            observation.lap.provenance.snapshot_manifest_sha256 == SNAPSHOT_DIGEST
            for observation in observations
        ),
        "correct historical race identity": (result.race_keys == ((2024, 4),)),
        "configuration provenance": (result.configuration_fingerprint == config.fingerprint),
        "deterministic extraction": (result == repeated),
        "deterministic fingerprint": (result.fingerprint == repeated.fingerprint),
    }

    print("=" * 90)
    print("F1-RSAI HISTORICAL TYRE STINT EXTRACTION")
    print("=" * 90)
    print("Race: 2024 Japanese Grand Prix")
    print("Execution mode: offline")
    print("Historical model fitting: not performed")
    print()

    print(
        f"{'Driver':<18}"
        f"{'Stint':>7}"
        f"{'Compound':>12}"
        f"{'First':>8}"
        f"{'Last':>8}"
        f"{'Eligible':>10}"
        f"{'Ref age':>10}"
        f"{'Max age':>10}"
    )

    print("-" * 90)

    for stint in result.stints:
        print(
            f"{stint.identity.driver_id:<18}"
            f"{stint.identity.stint_number:>7}"
            f"{stint.compound.value:>12}"
            f"{stint.first_lap:>8}"
            f"{stint.last_lap:>8}"
            f"{stint.eligible_lap_count:>10}"
            f"{stint.reference_age_laps:>10}"
            f"{stint.maximum_observed_age_laps:>10}"
        )

    print()
    print("EXTRACTION SUMMARY")
    print("-" * 90)

    print(
        json.dumps(
            result.summary(),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("PROVENANCE")
    print("-" * 90)

    print(
        json.dumps(
            {
                "canonical_fingerprint": CANONICAL_DIGEST,
                "source_dataset_fingerprint": (result.source_dataset_fingerprint),
                "configuration_fingerprint": (result.configuration_fingerprint),
                "extraction_fingerprint": result.fingerprint,
                "historical_model_fitted": False,
                "deployment_authorized": False,
            },
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("VERIFICATION RESULTS")
    print("-" * 90)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("-" * 90)

    print(f"Passed: {sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)

    print("HISTORICAL TYRE STINT EXTRACTION: PASS")


if __name__ == "__main__":
    main()
