import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from f1_rsai.data.canonical import QualityFlag
from f1_rsai.data.canonicalization import (
    CanonicalizationError,
    JolpicaLapCanonicalizer,
)
from f1_rsai.data.validation.jolpica_raw import (
    JolpicaRawValidationError,
)


@pytest.fixture
def acquisition_dir(tmp_path: Path) -> Path:
    """Create a minimal versioned Jolpica acquisition."""

    directory = tmp_path / "retrieved_test"
    directory.mkdir()

    retrieved_at = datetime(
        2026,
        9,
        22,
        6,
        1,
        21,
        tzinfo=UTC,
    ).isoformat()

    manifest = {
        "source": "jolpica",
        "endpoint": "2024/4/laps",
        "retrieved_at": retrieved_at,
        "request": {
            "page_size": 100,
            "params": {},
        },
        "pagination": {
            "pages_fetched": 1,
            "reported_total": 2,
        },
    }

    page = {
        "metadata": {
            "source": "jolpica",
            "endpoint": "2024/4/laps",
            "page_number": 1,
            "page_size": 100,
            "retrieved_at": retrieved_at,
        },
        "data": {
            "MRData": {
                "offset": "0",
                "limit": "100",
                "total": "2",
                "RaceTable": {
                    "season": "2024",
                    "round": "4",
                    "Races": [
                        {
                            "Laps": [
                                {
                                    "number": "1",
                                    "Timings": [
                                        {
                                            "driverId": "driver_a",
                                            "position": "1",
                                            "time": "1:32.456",
                                        },
                                        {
                                            "driverId": "driver_b",
                                            "position": "2",
                                            "time": "1:33.125",
                                        },
                                    ],
                                }
                            ]
                        }
                    ],
                },
            }
        },
    }

    (directory / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (directory / "page_0001.json").write_text(
        json.dumps(page),
        encoding="utf-8",
    )

    return directory


def test_canonicalizes_lap_records(
    acquisition_dir: Path,
) -> None:
    records = JolpicaLapCanonicalizer().canonicalize(acquisition_dir)

    assert len(records) == 2

    first = records[0]

    assert first.season == 2024
    assert first.round == 4
    assert first.driver_id == "driver_a"
    assert first.lap_number == 1
    assert first.lap_time_seconds == pytest.approx(92.456)
    assert first.position == 1
    assert first.source == "jolpica"
    assert first.source_record_id == "2024:4:driver_a:1"
    assert first.quality_flag == QualityFlag.VALID


def test_retrieval_timestamp_comes_from_manifest(
    acquisition_dir: Path,
) -> None:
    records = JolpicaLapCanonicalizer().canonicalize(acquisition_dir)

    assert records[0].retrieved_at == datetime(
        2026,
        9,
        22,
        6,
        1,
        21,
        tzinfo=UTC,
    )


def test_missing_timing_values_are_preserved(
    acquisition_dir: Path,
) -> None:
    page_path = acquisition_dir / "page_0001.json"
    page = json.loads(page_path.read_text(encoding="utf-8"))

    timing = page["data"]["MRData"]["RaceTable"]["Races"][0]["Laps"][0]["Timings"][0]

    timing["time"] = None
    timing["position"] = None

    page_path.write_text(
        json.dumps(page),
        encoding="utf-8",
    )

    records = JolpicaLapCanonicalizer().canonicalize(acquisition_dir)

    assert records[0].lap_time_seconds is None
    assert records[0].position is None
    assert records[0].quality_flag == QualityFlag.MISSING


def test_duplicate_logical_keys_are_rejected(
    acquisition_dir: Path,
) -> None:
    page_path = acquisition_dir / "page_0001.json"
    page = json.loads(page_path.read_text(encoding="utf-8"))

    timings = page["data"]["MRData"]["RaceTable"]["Races"][0]["Laps"][0]["Timings"]

    timings.append(timings[0].copy())

    page_path.write_text(
        json.dumps(page),
        encoding="utf-8",
    )

    with pytest.raises(
        CanonicalizationError,
        match="Duplicate canonical lap key",
    ):
        JolpicaLapCanonicalizer().canonicalize(acquisition_dir)


def test_naive_manifest_timestamp_is_rejected(
    acquisition_dir: Path,
) -> None:
    manifest_path = acquisition_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["retrieved_at"] = "2026-09-22T06:01:21"

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        CanonicalizationError,
        match="must be timezone-aware",
    ):
        JolpicaLapCanonicalizer().canonicalize(acquisition_dir)


def test_missing_manifest_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        JolpicaRawValidationError,
        match="Missing acquisition manifest",
    ):
        JolpicaLapCanonicalizer().canonicalize(tmp_path)


def test_invalid_acquisition_is_rejected_before_canonicalization(
    acquisition_dir: Path,
) -> None:
    """Canonicalization must reject structurally invalid acquisitions."""

    manifest_path = acquisition_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["pagination"]["pages_fetched"] = 2

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(JolpicaRawValidationError):
        JolpicaLapCanonicalizer().canonicalize(acquisition_dir)
