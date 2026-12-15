import json
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

import pandas as pd
import pytest

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.ingestion.fastf1_raw import (
    FASTF1_TABLE_FILES,
    FastF1RawIngestionError,
    FastF1RawIngestor,
    calculate_sha256,
)
from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawValidationError,
    FastF1RawValidator,
)


@pytest.fixture
def session_data():
    return FastF1SessionData(
        request=FastF1SessionRequest(
            season=2024,
            round=4,
        ),
        event_name="Japanese Grand Prix",
        session_name="Race",
        session_date=datetime(2024, 4, 7, 5, 0, tzinfo=UTC).replace(tzinfo=None),
        retrieved_at=datetime(2024, 4, 8, 7, 0, tzinfo=UTC),
        provider_version="3.10.0",
        laps=pd.DataFrame(
            {
                "DriverNumber": ["1", "1", "11"],
                "Driver": ["VER", "VER", "PER"],
                "LapNumber": [1.0, 2.0, 1.0],
                "LapTime": pd.to_timedelta(
                    [95.0, None, 96.0],
                    unit="s",
                ),
                "Time": pd.to_timedelta(
                    [100, 200, 101],
                    unit="s",
                ),
                "Stint": [1.0, 1.0, 1.0],
                "Compound": [
                    "MEDIUM",
                    "MEDIUM",
                    "SOFT",
                ],
                "TyreLife": [1.0, 2.0, 1.0],
                "FreshTyre": [True, True, True],
                "PitInTime": pd.to_timedelta(
                    [None, 200, None],
                    unit="s",
                ),
                "PitOutTime": pd.to_timedelta(
                    [None, None, None],
                    unit="s",
                ),
                "TrackStatus": ["1", "125", "1"],
                "Position": [1.0, None, 2.0],
                "IsAccurate": [True, False, True],
                "FastF1Generated": [
                    False,
                    True,
                    False,
                ],
                "Deleted": [False, True, False],
            }
        ),
        weather=pd.DataFrame(
            {
                "Time": pd.to_timedelta(
                    [60, 120],
                    unit="s",
                ),
                "AirTemp": [22.0, 23.0],
                "TrackTemp": [39.0, 40.0],
                "Humidity": [44.0, 43.0],
                "Pressure": [1012.5, 1012.4],
                "Rainfall": [False, True],
                "WindDirection": [179, 180],
                "WindSpeed": [2.1, 2.3],
            }
        ),
        race_control_messages=pd.DataFrame(
            {
                "Time": pd.to_datetime(
                    [
                        "2024-04-07 05:00:00",
                        "2024-04-07 05:05:00",
                    ]
                ),
                "Category": ["Flag", "Flag"],
                "Message": [
                    "GREEN FLAG",
                    "RED FLAG",
                ],
            }
        ),
        results=pd.DataFrame(
            {
                "DriverNumber": ["1", "11"],
                "DriverId": [
                    "max_verstappen",
                    "perez",
                ],
                "Abbreviation": ["VER", "PER"],
                "TeamName": [
                    "Red Bull Racing",
                    "Red Bull Racing",
                ],
            }
        ),
    )


@pytest.fixture
def ingestor(tmp_path):
    return FastF1RawIngestor(raw_dir=tmp_path / "raw")


@pytest.fixture
def snapshot(ingestor, session_data):
    return ingestor.save(session_data)


def read_manifest(snapshot):
    return json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))


def write_manifest(snapshot, manifest):
    (snapshot / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def test_snapshot_directory(snapshot):
    assert snapshot.is_dir()
    assert snapshot.parent.name == "2024_4_race"
    assert snapshot.name == ("retrieved_20240408T070000000000Z")


def test_file_inventory(snapshot):
    assert {path.name for path in snapshot.iterdir()} == {
        "manifest.json",
        *FASTF1_TABLE_FILES.values(),
    }


def test_manifest_identity(snapshot):
    manifest = read_manifest(snapshot)

    assert manifest["source"] == "fastf1"
    assert manifest["schema_version"] == "1.0.0"
    assert manifest["season"] == 2024
    assert manifest["round"] == 4
    assert manifest["session_name"] == "Race"
    assert manifest["provider_version"] == "3.10.0"


def test_manifest_storage_policy(snapshot):
    manifest = read_manifest(snapshot)

    assert manifest["storage"]["format"] == "parquet"
    assert manifest["storage"]["compression"] == "zstd"
    assert manifest["storage"]["index_preserved"] is False


@pytest.mark.parametrize(
    "name",
    list(FASTF1_TABLE_FILES),
)
def test_exact_dataframe_round_trip(
    snapshot,
    session_data,
    name,
):
    expected = getattr(
        session_data,
        name,
    ).reset_index(drop=True)

    actual = pd.read_parquet(snapshot / FASTF1_TABLE_FILES[name])

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=True,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "name",
    list(FASTF1_TABLE_FILES),
)
def test_table_metadata(
    snapshot,
    session_data,
    name,
):
    manifest = read_manifest(snapshot)
    metadata = manifest["tables"][name]
    table = getattr(session_data, name)

    path = snapshot / FASTF1_TABLE_FILES[name]

    assert metadata["row_count"] == len(table)
    assert metadata["column_count"] == len(table.columns)

    assert metadata["columns"] == list(table.columns)

    assert metadata["size_bytes"] == (path.stat().st_size)

    assert metadata["sha256"] == calculate_sha256(path)

    assert metadata["missing_values"] == {
        str(column): int(count) for column, count in table.isna().sum().items()
    }


def test_successful_validation(snapshot):
    report = FastF1RawValidator().validate(snapshot)

    assert report["valid"] is True
    assert report["table_count"] == 4
    assert report["total_records"] == 9

    for table in report["tables"].values():
        assert table["checksum_verified"] is True
        assert table["dtypes_verified"] is True
        assert table["missing_values_verified"] is True


def test_fetch_and_save(
    tmp_path,
    session_data,
):
    client = Mock()
    client.fetch_race.return_value = session_data

    ingestor = FastF1RawIngestor(
        client=client,
        raw_dir=tmp_path,
    )

    snapshot = ingestor.fetch_and_save(session_data.request)

    client.fetch_race.assert_called_once_with(session_data.request)

    assert snapshot.is_dir()


def test_overwrite_protection(
    ingestor,
    session_data,
    snapshot,
):
    original_manifest = (snapshot / "manifest.json").read_bytes()

    with pytest.raises(
        FastF1RawIngestionError,
        match="already exists",
    ):
        ingestor.save(session_data)

    assert (snapshot / "manifest.json").read_bytes() == original_manifest

    assert FastF1RawValidator().validate(snapshot)["valid"] is True


def test_multiple_snapshot_versions(
    ingestor,
    session_data,
    snapshot,
):
    updated = replace(
        session_data,
        retrieved_at=datetime(2024, 4, 8, 8, 0, tzinfo=UTC),
    )

    second = ingestor.save(updated)

    assert second != snapshot
    assert snapshot.is_dir()
    assert second.is_dir()


def test_naive_retrieval_timestamp(
    ingestor,
    session_data,
):
    invalid = replace(
        session_data,
        retrieved_at=(session_data.retrieved_at.replace(tzinfo=None)),
    )

    with pytest.raises(
        FastF1RawIngestionError,
        match="timezone-aware",
    ):
        ingestor.save(invalid)


@pytest.mark.parametrize(
    "name",
    list(FASTF1_TABLE_FILES),
)
def test_empty_table_rejected(
    ingestor,
    session_data,
    name,
):
    invalid = replace(
        session_data,
        **{
            name: getattr(
                session_data,
                name,
            ).iloc[:0]
        },
    )

    with pytest.raises(
        FastF1RawIngestionError,
        match="empty table",
    ):
        ingestor.save(invalid)


def test_duplicate_columns_rejected(
    ingestor,
    session_data,
):
    laps = pd.concat(
        [
            session_data.laps,
            session_data.laps[["DriverNumber"]],
        ],
        axis=1,
    )

    invalid = replace(
        session_data,
        laps=laps,
    )

    with pytest.raises(
        FastF1RawIngestionError,
        match="Duplicate columns",
    ):
        ingestor.save(invalid)


def test_non_string_columns_rejected(
    ingestor,
    session_data,
):
    laps = session_data.laps.copy()
    laps[123] = 1

    invalid = replace(
        session_data,
        laps=laps,
    )

    with pytest.raises(
        FastF1RawIngestionError,
        match="column names must be strings",
    ):
        ingestor.save(invalid)


def test_failed_write_cleanup(
    ingestor,
    session_data,
    monkeypatch,
):
    original = FastF1RawIngestor._write_table

    def failing_write(table, output_path):
        if output_path.name == "weather.parquet":
            raise OSError("Simulated disk failure")

        return original(
            table,
            output_path,
        )

    monkeypatch.setattr(
        FastF1RawIngestor,
        "_write_table",
        staticmethod(failing_write),
    )

    with pytest.raises(
        FastF1RawIngestionError,
        match="Failed to persist",
    ):
        ingestor.save(session_data)

    race_dir = ingestor.raw_dir / "2024_4_race"

    assert race_dir.is_dir()
    assert [path for path in race_dir.iterdir() if path.name != ".snapshot.lock"] == []


def test_missing_snapshot_directory(tmp_path):
    with pytest.raises(
        FastF1RawValidationError,
        match="does not exist",
    ):
        FastF1RawValidator().validate(tmp_path / "missing")


def test_missing_manifest(snapshot):
    (snapshot / "manifest.json").unlink()

    with pytest.raises(
        FastF1RawValidationError,
        match="manifest",
    ):
        FastF1RawValidator().validate(snapshot)


def test_invalid_manifest_json(snapshot):
    (snapshot / "manifest.json").write_text(
        "{invalid-json",
        encoding="utf-8",
    )

    with pytest.raises(
        FastF1RawValidationError,
        match="Unable to read",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "value",
    [[], None, 123, "invalid"],
)
def test_non_object_manifest(snapshot, value):
    write_manifest(snapshot, value)

    with pytest.raises(
        FastF1RawValidationError,
        match="JSON object",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "field",
    [
        "source",
        "schema_version",
        "season",
        "round",
        "event_name",
        "session_date",
        "retrieved_at",
        "created_at",
        "request",
        "storage",
        "tables",
    ],
)
def test_missing_manifest_field(
    snapshot,
    field,
):
    manifest = read_manifest(snapshot)
    del manifest[field]
    write_manifest(snapshot, manifest)

    with pytest.raises(
        FastF1RawValidationError,
        match="Missing manifest fields",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "field,value",
    [
        ("source", "jolpica"),
        ("schema_version", "99.0.0"),
        ("season", 2017),
        ("season", True),
        ("round", 0),
        ("round", "4"),
        ("event_name", ""),
        ("provider_version", ""),
        ("session_name", "Qualifying"),
        ("session_date", "invalid"),
        ("retrieved_at", "2024-04-08T07:00:00"),
        ("created_at", "2024-04-08T07:00:00"),
        (
            "created_at",
            "2024-04-07T07:00:00+00:00",
        ),
        ("request", {}),
        ("storage", []),
        ("tables", {}),
    ],
)
def test_invalid_manifest_field(
    snapshot,
    field,
    value,
):
    manifest = read_manifest(snapshot)
    manifest[field] = value
    write_manifest(snapshot, manifest)

    with pytest.raises(FastF1RawValidationError):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "name",
    list(FASTF1_TABLE_FILES),
)
def test_missing_table(snapshot, name):
    (snapshot / FASTF1_TABLE_FILES[name]).unlink()

    with pytest.raises(
        FastF1RawValidationError,
        match="file inventory",
    ):
        FastF1RawValidator().validate(snapshot)


def test_unexpected_file(snapshot):
    (snapshot / "unexpected.txt").write_text(
        "unexpected",
        encoding="utf-8",
    )

    with pytest.raises(
        FastF1RawValidationError,
        match="file inventory",
    ):
        FastF1RawValidator().validate(snapshot)


def test_file_size_corruption(snapshot):
    path = snapshot / "laps.parquet"

    with path.open("ab") as file:
        file.write(b"corruption")

    with pytest.raises(
        FastF1RawValidationError,
        match="File size mismatch",
    ):
        FastF1RawValidator().validate(snapshot)


def test_same_size_checksum_corruption(snapshot):
    path = snapshot / "laps.parquet"

    content = bytearray(path.read_bytes())

    content[len(content) // 2] ^= 1

    path.write_bytes(content)

    with pytest.raises(
        FastF1RawValidationError,
        match="Checksum mismatch",
    ):
        FastF1RawValidator().validate(snapshot)


def test_invalid_parquet_with_matching_checksum(
    snapshot,
):
    path = snapshot / "laps.parquet"

    path.write_bytes(b"not a parquet file")

    manifest = read_manifest(snapshot)
    metadata = manifest["tables"]["laps"]

    metadata["size_bytes"] = path.stat().st_size

    metadata["sha256"] = calculate_sha256(path)

    write_manifest(snapshot, manifest)

    with pytest.raises(
        FastF1RawValidationError,
        match="Unable to read Parquet",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "filename",
    [
        "../laps.parquet",
        "../../secret.txt",
        "weather.parquet",
        "C:/secret.txt",
    ],
)
def test_unsafe_table_filename(
    snapshot,
    filename,
):
    manifest = read_manifest(snapshot)

    manifest["tables"]["laps"]["file"] = filename

    write_manifest(snapshot, manifest)

    with pytest.raises(
        FastF1RawValidationError,
        match="Unexpected table filename",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "field,value",
    [
        ("row_count", 999),
        ("column_count", 999),
        ("columns", ["invalid"]),
        ("missing_values", {}),
        ("pandas_dtypes", {}),
        ("size_bytes", 0),
        ("sha256", "0" * 64),
    ],
)
def test_inconsistent_table_metadata(
    snapshot,
    field,
    value,
):
    manifest = read_manifest(snapshot)

    manifest["tables"]["laps"][field] = value

    write_manifest(snapshot, manifest)

    with pytest.raises(FastF1RawValidationError):
        FastF1RawValidator().validate(snapshot)


def test_validation_does_not_modify_snapshot(
    snapshot,
):
    before = {path.name: calculate_sha256(path) for path in snapshot.iterdir()}

    FastF1RawValidator().validate(snapshot)

    after = {path.name: calculate_sha256(path) for path in snapshot.iterdir()}

    assert before == after
