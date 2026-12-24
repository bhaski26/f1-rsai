"""Phase 11.3 historical library orchestration regression tests."""

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
)
from f1_rsai.dashboard.dashboard_library import (
    HistoricalLibraryError,
    RaceLibraryPaths,
    import_races,
    main,
    make_request,
    plan_import,
    verify_collection,
)
from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_race_catalog import (
    FastF1RaceCatalog,
    FastF1RaceEvent,
)
from f1_rsai.data.fastf1_season_discovery import (
    FastF1SeasonDiscovery,
)
from f1_rsai.data.ingestion.fastf1_raw import (
    FastF1RawIngestor,
)

SESSION_DATE = datetime(
    2024,
    4,
    7,
    5,
    tzinfo=UTC,
)

RETRIEVED_AT = datetime(
    2024,
    4,
    8,
    7,
    tzinfo=UTC,
)


def publish_synthetic_snapshot(
    paths: RaceLibraryPaths,
) -> Path:
    """Create an explicitly synthetic provider-level test fixture."""

    request = FastF1SessionRequest(
        2024,
        4,
    )

    data = FastF1SessionData(
        request=request,
        event_name="Synthetic historical acceptance fixture",
        session_name="Race",
        session_date=SESSION_DATE,
        retrieved_at=RETRIEVED_AT,
        provider_version="3.10.0",
        laps=pd.DataFrame(
            {
                "DriverNumber": ["1", "1"],
                "Driver": ["TST", "TST"],
                "LapNumber": [1.0, 2.0],
                "LapTime": pd.to_timedelta(
                    [90.0, 91.0],
                    unit="s",
                ),
                "LapStartTime": pd.to_timedelta(
                    [10.0, 100.0],
                    unit="s",
                ),
                "Time": pd.to_timedelta(
                    [100.0, 191.0],
                    unit="s",
                ),
                "Stint": [1.0, 1.0],
                "Compound": [
                    "MEDIUM",
                    "MEDIUM",
                ],
                "TyreLife": [1.0, 2.0],
                "FreshTyre": [True, True],
                "PitInTime": pd.to_timedelta(
                    [None, None],
                    unit="s",
                ),
                "PitOutTime": pd.to_timedelta(
                    [None, None],
                    unit="s",
                ),
                "TrackStatus": ["1", "1"],
                "Position": [1.0, 1.0],
                "IsAccurate": [True, True],
                "FastF1Generated": [
                    False,
                    False,
                ],
                "Deleted": [False, False],
            }
        ),
        weather=pd.DataFrame(
            {
                "Time": pd.to_timedelta(
                    [60.0],
                    unit="s",
                ),
                "AirTemp": [22.0],
                "TrackTemp": [39.0],
                "Humidity": [44.0],
                "Pressure": [1012.5],
                "Rainfall": [False],
                "WindDirection": [180],
                "WindSpeed": [2.0],
            }
        ),
        race_control_messages=pd.DataFrame(
            {
                "Time": pd.to_datetime([SESSION_DATE]),
                "Category": ["Flag"],
                "Message": ["GREEN FLAG"],
                "Flag": ["GREEN"],
                "Scope": ["Track"],
            }
        ),
        results=pd.DataFrame(
            {
                "DriverNumber": ["1"],
                "DriverId": ["test_driver"],
                "Abbreviation": ["TST"],
                "TeamName": ["Synthetic Test Team"],
                "Position": [1.0],
                "ClassifiedPosition": ["1"],
                "GridPosition": [1.0],
                "Laps": [2.0],
                "Status": ["Finished"],
            }
        ),
    )

    client = FastF1Client(
        config=FastF1AcquisitionConfig(
            mode=AcquisitionMode.SNAPSHOT_ONLY,
            raw_dir=paths.raw_dir,
            cache_dir=paths.cache_dir,
        )
    )

    ingestor = FastF1RawIngestor(
        client=client,
        raw_dir=paths.raw_dir,
    )

    return ingestor.save(data)


def test_library_storage_paths_are_separated(
    tmp_path: Path,
) -> None:
    paths = RaceLibraryPaths.create(tmp_path)

    assert paths.raw_dir == (tmp_path / "raw" / "fastf1")

    assert paths.cache_dir == (tmp_path / "cache" / "fastf1")

    assert paths.canonical_dir == (tmp_path / "processed" / "fastf1" / "canonical")

    assert not paths.raw_dir.exists()

    assert not paths.canonical_dir.exists()


def test_overlapping_storage_paths_are_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(HistoricalLibraryError):
        RaceLibraryPaths.create(
            tmp_path,
            canonical_dir=(tmp_path / "raw" / "fastf1" / "nested"),
        )


def test_online_plan_does_not_contact_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = RaceLibraryPaths.create(tmp_path)

    provider = Mock(side_effect=AssertionError("Planning must not contact the provider."))

    monkeypatch.setattr(
        FastF1Client,
        "fetch_race",
        provider,
    )

    request = make_request(
        (
            FastF1SessionRequest(
                2024,
                4,
            ),
        )
    )

    plan = plan_import(
        paths,
        request,
        AcquisitionMode.ONLINE,
    )

    provider.assert_not_called()

    assert plan["network_contacted"] is False

    assert plan["acquisition_count"] == 1

    assert plan["reuse_count"] == 0

    assert not paths.canonical_dir.exists()


def test_snapshot_only_import_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = RaceLibraryPaths.create(tmp_path)

    publish_synthetic_snapshot(paths)

    provider = Mock(side_effect=AssertionError("Snapshot-only import must remain offline."))

    monkeypatch.setattr(
        FastF1Client,
        "fetch_race",
        provider,
    )

    request = make_request(
        (
            FastF1SessionRequest(
                2024,
                4,
            ),
        )
    )

    first = import_races(
        paths,
        request,
        AcquisitionMode.SNAPSHOT_ONLY,
    )

    assert first.complete

    assert first.collection is not None

    assert first.collection.race_count == 1

    assert first.collection.lap_count == 2

    verified = verify_collection(
        paths,
        first.collection.fingerprint,
    )

    assert verified == first.collection

    catalog = HistoricalRaceLibrary(paths.canonical_dir).catalog_payload()

    assert len(catalog["sessions"]) == 1

    session = catalog["sessions"][0]

    assert session["event_name"] == ("Synthetic historical acceptance fixture")

    assert session["season"] == 2024

    assert session["round_number"] == 4

    second = import_races(
        paths,
        request,
        AcquisitionMode.SNAPSHOT_ONLY,
    )

    assert second.complete

    assert second.collection is not None

    assert (
        second.collection.canonical_dataset_fingerprint
        == first.collection.canonical_dataset_fingerprint
    )

    assert len(list(paths.canonical_dir.glob("*.json"))) == 1

    provider.assert_not_called()


def test_partial_import_requires_explicit_publication_policy(
    tmp_path: Path,
) -> None:
    paths = RaceLibraryPaths.create(tmp_path)

    publish_synthetic_snapshot(paths)

    request = make_request(
        (
            FastF1SessionRequest(
                2024,
                4,
            ),
            FastF1SessionRequest(
                2024,
                5,
            ),
        )
    )

    incomplete = import_races(
        paths,
        request,
        AcquisitionMode.SNAPSHOT_ONLY,
    )

    assert not incomplete.complete

    assert incomplete.collection is None

    assert incomplete.acquisition.successful_count == 1

    assert not list(paths.canonical_dir.glob("*.json"))

    partial = import_races(
        paths,
        request,
        AcquisitionMode.SNAPSHOT_ONLY,
        allow_partial=True,
    )

    assert not partial.complete

    assert partial.collection is not None

    assert partial.collection.race_count == 1

    assert partial.collection.requested_races == 2

    assert partial.as_dict()["status"] == "partial"


def test_multi_season_requests_are_ordered_and_bounded() -> None:
    request = make_request(
        (
            FastF1SessionRequest(
                2024,
                4,
            ),
            FastF1SessionRequest(
                2023,
                10,
            ),
        )
    )

    assert request.seasons == (
        2023,
        2024,
    )

    assert request.races[0].season == 2023

    with pytest.raises(ValueError):
        make_request(
            (
                FastF1SessionRequest(
                    2024,
                    4,
                ),
                FastF1SessionRequest(
                    2024,
                    4,
                ),
            )
        )

    with pytest.raises(HistoricalLibraryError):
        make_request(
            tuple(
                FastF1SessionRequest(
                    2024,
                    number,
                )
                for number in range(
                    1,
                    66,
                )
            )
        )


def test_discovery_cli_returns_provider_schedule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = FastF1RaceCatalog(
        events=(
            FastF1RaceEvent(
                season=2024,
                round_number=4,
                event_name="Synthetic discovery fixture",
                country="Test Country",
                location="Test Circuit",
                scheduled_at=SESSION_DATE,
            ),
        )
    )

    discover = Mock(return_value=fixture)

    monkeypatch.setattr(
        FastF1SeasonDiscovery,
        "discover",
        discover,
    )

    result = main(
        [
            "--data-root",
            str(tmp_path),
            "discover",
            "--season",
            "2024",
            "--online",
        ]
    )

    assert result == 0

    output = json.loads(capsys.readouterr().out)

    assert output["race_count"] == 1

    assert output["races"][0]["round_number"] == 4

    discover.assert_called_once_with(2024)


def test_discovery_requires_explicit_online_authorization(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--data-root",
                str(tmp_path),
                "discover",
                "--season",
                "2024",
            ]
        )

    assert error.value.code == 2


def test_missing_offline_import_has_nonzero_exit_status(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = main(
        [
            "--data-root",
            str(tmp_path),
            "import",
            "--season",
            "2024",
            "--round",
            "4",
        ]
    )

    assert result == 2

    output = json.loads(capsys.readouterr().out)

    assert output["complete"] is False

    assert output["collection_fingerprint"] is None

    assert output["coverage"]["missing"] == 1


def test_collection_inspection_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = RaceLibraryPaths.create(tmp_path)

    publish_synthetic_snapshot(paths)

    imported = import_races(
        paths,
        make_request(
            (
                FastF1SessionRequest(
                    2024,
                    4,
                ),
            )
        ),
        AcquisitionMode.SNAPSHOT_ONLY,
    )

    assert imported.collection is not None

    result = main(
        [
            "--data-root",
            str(tmp_path),
            "inspect",
            "--fingerprint",
            imported.collection.fingerprint,
        ]
    )

    assert result == 0

    output = json.loads(capsys.readouterr().out)

    assert output["verified"] is True

    assert output["collection"]["race_count"] == 1

    assert output["deployment_authorized"] is False
