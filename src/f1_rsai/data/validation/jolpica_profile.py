from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

def find_internal_lap_gaps(laps: list[int]) -> list[int]:
    """Return lap numbers missing between a driver's first and last observed laps."""

    if not laps:
        return []

    observed = set(laps)

    return [
        lap
        for lap in range(min(observed), max(observed) + 1)
        if lap not in observed
    ]

class JolpicaRawProfiler:
    """Profile a validated Jolpica raw acquisition."""

    def profile(self, acquisition_dir: Path | str) -> dict[str, Any]:
        """Build a structural profile of a Jolpica acquisition."""

        acquisition_path = Path(acquisition_dir)

        manifest_path = acquisition_path / "manifest.json"

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        page_paths = sorted(
            acquisition_path.glob("page_*.json")
        )

        total_records = 0
        lap_numbers: list[int] = []
        drivers: Counter[str] = Counter()
        records_per_lap: Counter[int] = Counter()
        driver_lap_pairs: list[tuple[str, int]] = []
        driver_laps: dict[str, list[int]] = {}

        for page_path in page_paths:
            payload = json.loads(
                page_path.read_text(encoding="utf-8")
            )

            mrdata = payload["data"]["MRData"]

            race_table = mrdata.get("RaceTable", {})
            races = race_table.get("Races", [])

            for race in races:
                laps = race.get("Laps", [])

                for lap in laps:
                    lap_number = int(lap["number"])

                    lap_numbers.append(lap_number)
                    records_per_lap[lap_number] += len(
                        lap.get("Timings", [])
                    )

                    for timing in lap.get("Timings", []):
                        driver_id = timing.get("driverId")

                        if driver_id is not None:
                            drivers[driver_id] += 1
                            driver_lap_pairs.append(
                                (driver_id, lap_number)
                            )
                            driver_laps.setdefault(
                                driver_id,
                                []
                            ).append(lap_number)

                        total_records += 1

        duplicate_pairs = [
            list(pair)
            for pair, count in Counter(driver_lap_pairs).items()
            if count > 1
        ]

        driver_lap_ranges = {
            driver_id: {
                "min": min(laps),
                "max": max(laps),
                "count": len(laps),
            }
            for driver_id, laps in sorted(
                driver_laps.items()
            )
        }

        driver_internal_lap_gaps = {
            driver_id: find_internal_lap_gaps(laps)
            for driver_id, laps in sorted(
                driver_laps.items()
            )
        }

        drivers_with_internal_gaps = [
            driver_id
            for driver_id, gaps in driver_internal_lap_gaps.items()
            if gaps
        ]

        profile = {
            "source": manifest["source"],
            "endpoint": manifest["endpoint"],
            "reported_total": manifest["pagination"][
                "reported_total"
            ],
            "pages_fetched": manifest["pagination"][
                "pages_fetched"
            ],
            "observed_records": total_records,
            "lap_range": {
                "min": min(lap_numbers) if lap_numbers else None,
                "max": max(lap_numbers) if lap_numbers else None,
            },
            "unique_laps": len(set(lap_numbers)),
            "unique_drivers": len(drivers),
            "drivers": dict(sorted(drivers.items())),
            "driver_lap_ranges": driver_lap_ranges,
            "driver_internal_lap_gaps": driver_internal_lap_gaps,
            "internal_gap_driver_count": len(
                drivers_with_internal_gaps
            ),
            "drivers_with_internal_gaps": drivers_with_internal_gaps,
            "records_per_lap": dict(
                sorted(records_per_lap.items())
            ),
            "duplicate_driver_lap_pairs": duplicate_pairs,
            "duplicate_driver_lap_count": len(
                duplicate_pairs
            ),
        }

        return profile