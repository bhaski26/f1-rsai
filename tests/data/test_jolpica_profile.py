import json
from pathlib import Path

from f1_rsai.data.validation.jolpica_profile import (
    JolpicaRawProfiler,
    find_internal_lap_gaps,
)


def create_profile_acquisition(tmp_path: Path) -> Path:
    """Create a small valid acquisition for profiling."""

    acquisition_dir = tmp_path / "retrieved_test"
    acquisition_dir.mkdir()

    manifest = {
        "source": "jolpica",
        "endpoint": "2024/4/laps",
        "retrieved_at": "2026-09-22T06:01:21+00:00",
        "request": {
            "page_size": 100,
            "params": {},
        },
        "pagination": {
            "pages_fetched": 1,
            "reported_total": 3,
        },
    }

    (acquisition_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    payload = {
        "metadata": {
            "source": "jolpica",
            "endpoint": "2024/4/laps",
            "page_number": 1,
            "page_size": 100,
            "retrieved_at": "2026-09-22T06:01:21+00:00",
        },
        "data": {
            "MRData": {
                "offset": "0",
                "limit": "100",
                "total": "3",
                "RaceTable": {
                    "season": "2024",
                    "round": "4",
                    "Races": [
                        {
                            "raceName": "Japanese Grand Prix",
                            "Laps": [
                                {
                                    "number": "1",
                                    "Timings": [
                                        {
                                            "driverId": "driver_a",
                                            "time": "1:30.000",
                                            "position": "1",
                                        },
                                        {
                                            "driverId": "driver_b",
                                            "time": "1:31.000",
                                            "position": "2",
                                        },
                                    ],
                                },
                                {
                                    "number": "2",
                                    "Timings": [
                                        {
                                            "driverId": "driver_a",
                                            "time": "1:29.500",
                                            "position": "1",
                                        }
                                    ],
                                },
                            ],
                        }
                    ],
                },
            }
        },
    }

    (acquisition_dir / "page_0001.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    return acquisition_dir


def test_profile_counts_observed_records(tmp_path: Path):
    """Profiler should count individual lap timing records."""

    acquisition_dir = create_profile_acquisition(tmp_path)

    profile = JolpicaRawProfiler().profile(
        acquisition_dir
    )

    assert profile["reported_total"] == 3
    assert profile["observed_records"] == 3


def test_profile_identifies_lap_range(tmp_path: Path):
    """Profiler should identify the observed lap range."""

    acquisition_dir = create_profile_acquisition(tmp_path)

    profile = JolpicaRawProfiler().profile(
        acquisition_dir
    )

    assert profile["lap_range"] == {
        "min": 1,
        "max": 2,
    }

    assert profile["unique_laps"] == 2


def test_profile_counts_drivers(tmp_path: Path):
    """Profiler should count timing records per driver."""

    acquisition_dir = create_profile_acquisition(tmp_path)

    profile = JolpicaRawProfiler().profile(
        acquisition_dir
    )

    assert profile["unique_drivers"] == 2

    assert profile["drivers"] == {
        "driver_a": 2,
        "driver_b": 1,
    }


def test_profile_counts_records_per_lap(tmp_path: Path):
    """Profiler should count timing records per lap."""

    acquisition_dir = create_profile_acquisition(tmp_path)

    profile = JolpicaRawProfiler().profile(
        acquisition_dir
    )

    assert profile["records_per_lap"] == {
        1: 2,
        2: 1,
    }


def test_profile_detects_duplicate_driver_lap_pairs(
    tmp_path: Path,
):
    """Profiler should identify duplicate driver/lap pairs."""

    acquisition_dir = create_profile_acquisition(tmp_path)

    page_path = acquisition_dir / "page_0001.json"

    payload = json.loads(
        page_path.read_text(encoding="utf-8")
    )

    timings = (
        payload["data"]["MRData"]["RaceTable"]["Races"][0][
            "Laps"
        ][0]["Timings"]
    )

    timings.append(
        {
            "driverId": "driver_a",
            "time": "1:30.500",
            "position": "1",
        }
    )

    page_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    profile = JolpicaRawProfiler().profile(
        acquisition_dir
    )

    assert profile["duplicate_driver_lap_count"] == 1
    assert profile["duplicate_driver_lap_pairs"] == [
        ["driver_a", 1]
    ]

def test_profile_reports_driver_lap_ranges(
    tmp_path: Path,
):
    """Profiler should report each driver's observed lap range."""

    acquisition_dir = create_profile_acquisition(tmp_path)

    profile = JolpicaRawProfiler().profile(
        acquisition_dir
    )

    assert profile["driver_lap_ranges"] == {
        "driver_a": {
            "min": 1,
            "max": 2,
            "count": 2,
        },
        "driver_b": {
            "min": 1,
            "max": 1,
            "count": 1,
        },
    }

def test_find_internal_lap_gaps() -> None:
    """Internal missing laps should be identified."""

    assert find_internal_lap_gaps(
        [1, 2, 3, 4, 5]
    ) == []

    assert find_internal_lap_gaps(
        [1, 2, 4, 5]
    ) == [3]

    assert find_internal_lap_gaps(
        [1, 2, 5, 6, 8]
    ) == [3, 4, 7]

    assert find_internal_lap_gaps(
        [1]
    ) == []

def test_profile_reports_internal_gap_summary(
    tmp_path: Path,
) -> None:
    """Profiler should summarize drivers with internal lap gaps."""

    acquisition_dir = create_profile_acquisition(tmp_path)

    profile = JolpicaRawProfiler().profile(
        acquisition_dir
    )

    assert profile["internal_gap_driver_count"] == 0
    assert profile["drivers_with_internal_gaps"] == []