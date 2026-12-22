from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_offline import FastF1OfflineClient
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
)
from f1_rsai.data.ingestion.fastf1_raw import (
    FastF1RawIngestionError,
    FastF1RawIngestor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fastf1"

RACE = FastF1SessionRequest(2024, 4)


@pytest.fixture
def session_data():
    references = FastF1SnapshotCatalog(SOURCE_RAW_DIR).discover(
        RACE.season,
        RACE.round,
    )

    if not references:
        pytest.skip("Japanese GP reference snapshot is unavailable.")

    result = FastF1OfflineClient(raw_dir=SOURCE_RAW_DIR).fetch_race(RACE)

    return replace(
        result.data,
        retrieved_at=datetime.now(UTC),
    )


@pytest.fixture
def ingestor(tmp_path):
    return FastF1RawIngestor(raw_dir=tmp_path / "raw")


def test_callback_runs_before_snapshot_becomes_visible(
    ingestor,
    session_data,
):
    observed = []

    def before_publication(directory):
        assert not directory.exists()

        references = FastF1SnapshotCatalog(ingestor.raw_dir).discover(
            RACE.season,
            RACE.round,
        )

        assert references == ()

        staging = tuple(
            path
            for path in directory.parent.iterdir()
            if path.is_dir() and path.name.startswith(".retrieved_")
        )

        assert len(staging) == 1
        assert (staging[0] / "manifest.json").is_file()
        assert (staging[0] / "laps.parquet").is_file()
        assert (staging[0] / "weather.parquet").is_file()
        assert (staging[0] / "race_control_messages.parquet").is_file()
        assert (staging[0] / "results.parquet").is_file()

        observed.append(directory)

    directory = ingestor.save(
        session_data,
        before_publication=before_publication,
    )

    assert observed == [directory]
    assert directory.is_dir()

    result = FastF1OfflineClient(raw_dir=ingestor.raw_dir).fetch_race(RACE)

    assert result.data.request == RACE
    assert result.data.retrieved_at == session_data.retrieved_at


def test_collision_does_not_invoke_publication_callback(
    ingestor,
    session_data,
):
    directory = ingestor.save(session_data)

    original_manifest = (directory / "manifest.json").read_bytes()

    callback = Mock()

    with pytest.raises(
        FastF1RawIngestionError,
        match="already exists",
    ):
        ingestor.save(
            session_data,
            before_publication=callback,
        )

    callback.assert_not_called()

    assert (directory / "manifest.json").read_bytes() == original_manifest


def test_callback_failure_prevents_publication(
    ingestor,
    session_data,
):
    callback = Mock(side_effect=RuntimeError("Simulated checkpoint failure"))

    with pytest.raises(FastF1RawIngestionError):
        ingestor.save(
            session_data,
            before_publication=callback,
        )

    callback.assert_called_once()

    references = FastF1SnapshotCatalog(ingestor.raw_dir).discover(
        RACE.season,
        RACE.round,
    )

    assert references == ()

    race_directory = ingestor.raw_dir / "2024_4_race"

    assert not any(
        path.is_dir() and path.name.startswith(".retrieved_") for path in race_directory.iterdir()
    )


def test_callback_interrupt_prevents_publication(
    ingestor,
    session_data,
):
    callback = Mock(side_effect=KeyboardInterrupt)

    with pytest.raises(KeyboardInterrupt):
        ingestor.save(
            session_data,
            before_publication=callback,
        )

    callback.assert_called_once()

    references = FastF1SnapshotCatalog(ingestor.raw_dir).discover(
        RACE.season,
        RACE.round,
    )

    assert references == ()

    race_directory = ingestor.raw_dir / "2024_4_race"

    assert not any(
        path.is_dir() and path.name.startswith(".retrieved_") for path in race_directory.iterdir()
    )


def test_invalid_callback_rejected_before_storage(
    ingestor,
    session_data,
):
    with pytest.raises(
        FastF1RawIngestionError,
        match="callback must be callable",
    ):
        ingestor.save(
            session_data,
            before_publication="invalid",
        )

    assert not ingestor.raw_dir.exists()


def test_invalid_snapshot_does_not_invoke_callback(
    ingestor,
    session_data,
):
    invalid_data = replace(
        session_data,
        laps=session_data.laps.iloc[0:0].copy(),
    )

    callback = Mock()

    with pytest.raises(FastF1RawIngestionError):
        ingestor.save(
            invalid_data,
            before_publication=callback,
        )

    callback.assert_not_called()

    references = FastF1SnapshotCatalog(ingestor.raw_dir).discover(
        RACE.season,
        RACE.round,
    )

    assert references == ()
