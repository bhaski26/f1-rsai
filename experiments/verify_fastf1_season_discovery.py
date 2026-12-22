from datetime import UTC, datetime

from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_planner import FastF1BatchPlanner
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_season_discovery import FastF1SeasonDiscovery


def main() -> None:
    config = FastF1AcquisitionConfig(
        mode=AcquisitionMode.ONLINE,
    )

    discovery = FastF1SeasonDiscovery(config)

    catalog = discovery.discover_many(
        (2023, 2024),
        cutoff=datetime(2025, 1, 1, tzinfo=UTC),
    )

    print("=" * 65)
    print("FASTF1 MULTI-SEASON DISCOVERY")
    print("=" * 65)

    print("Seasons:", catalog.seasons)
    print("Total races:", len(catalog.events))

    for season in catalog.seasons:
        season_catalog = catalog.for_season(season)

        print()
        print(f"Season {season}: " f"{len(season_catalog.events)} races")

        for event in season_catalog.events:
            print(
                f"  Round {event.round_number:02d} | "
                f"{event.event_name} | "
                f"{event.scheduled_at.isoformat()}"
            )

    assert catalog.seasons == (2023, 2024)
    assert len(catalog.for_season(2023).events) == 22
    assert len(catalog.for_season(2024).events) == 24

    request = FastF1BatchRequest(races=catalog.requests)

    plan = FastF1BatchPlanner(FastF1BatchConfig(acquisition=config)).build(request)

    print()
    print("BATCH ACQUISITION PLAN")
    print("Requested:", request.race_count)
    print("Acquire:", plan.acquisition_count)
    print("Reuse:", plan.reuse_count)
    print("Missing:", plan.missing_count)

    assert request.race_count == 46

    assert plan.acquisition_count + plan.reuse_count + plan.missing_count == request.race_count

    assert plan.missing_count == 0

    print()
    print("MULTI-SEASON DISCOVERY: PASS")


if __name__ == "__main__":
    main()
