from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest
from test_fastf1_raw import (
    read_manifest,
    write_manifest,
)

from f1_rsai.data.fastf1_storage import (
    FASTF1_TABLE_FILES,
    calculate_sha256,
)
from f1_rsai.data.ingestion.fastf1_reader import (
    FastF1SnapshotReader,
    FastF1SnapshotReadError,
)
from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawValidationError,
    FastF1RawValidator,
)


def test_public_validated_snapshot_api(snapshot):
    validated = FastF1RawValidator().validate_and_load(snapshot)

    assert validated.report["valid"] is True
    assert validated.manifest["season"] == 2024
    assert validated.manifest["round"] == 4
    assert set(validated.tables) == set(FASTF1_TABLE_FILES)


@pytest.mark.parametrize(
    "name",
    list(FASTF1_TABLE_FILES),
)
def test_validated_dataframe_values(
    snapshot,
    session_data,
    name,
):
    validated = FastF1RawValidator().validate_and_load(snapshot)

    expected = getattr(
        session_data,
        name,
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        validated.tables[name],
        expected,
        check_dtype=True,
        check_exact=True,
    )


def test_validation_report_compatibility(snapshot):
    validator = FastF1RawValidator()

    report = validator.validate(snapshot)

    validated = validator.validate_and_load(snapshot)

    assert report == validated.report


def test_single_pass_parquet_decoding(snapshot):
    with patch(
        "pandas.read_parquet",
        wraps=pd.read_parquet,
    ) as reader:
        FastF1RawValidator().validate_and_load(snapshot)

    assert reader.call_count == len(FASTF1_TABLE_FILES)


def test_offline_reader_single_pass(snapshot):
    with patch(
        "pandas.read_parquet",
        wraps=pd.read_parquet,
    ) as reader:
        FastF1SnapshotReader().read(snapshot)

    assert reader.call_count == len(FASTF1_TABLE_FILES)


def test_offline_reader_session_metadata(
    snapshot,
    session_data,
):
    loaded = FastF1SnapshotReader().read(snapshot)

    assert loaded.request == session_data.request
    assert loaded.event_name == session_data.event_name
    assert loaded.session_name == session_data.session_name
    assert loaded.session_date == session_data.session_date
    assert loaded.retrieved_at == session_data.retrieved_at
    assert loaded.provider_version == session_data.provider_version


@pytest.mark.parametrize(
    "name",
    list(FASTF1_TABLE_FILES),
)
def test_offline_reader_exact_dataframe_values(
    snapshot,
    session_data,
    name,
):
    loaded = FastF1SnapshotReader().read(snapshot)

    expected = getattr(
        session_data,
        name,
    ).reset_index(drop=True)

    actual = getattr(
        loaded,
        name,
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=True,
        check_exact=True,
    )


def test_offline_reader_missing_snapshot(tmp_path):
    with pytest.raises(
        FastF1SnapshotReadError,
        match="Unable to load",
    ):
        FastF1SnapshotReader().read(tmp_path / "missing")


def test_offline_reader_corrupted_snapshot(snapshot):
    path = snapshot / "laps.parquet"

    with path.open("ab") as file:
        file.write(b"corruption")

    with pytest.raises(
        FastF1SnapshotReadError,
        match="Unable to load",
    ) as captured:
        FastF1SnapshotReader().read(snapshot)

    assert isinstance(
        captured.value.__cause__,
        FastF1RawValidationError,
    )


def test_offline_reader_does_not_modify_files(snapshot):
    before = {path.name: calculate_sha256(path) for path in snapshot.iterdir()}

    FastF1SnapshotReader().read(snapshot)

    after = {path.name: calculate_sha256(path) for path in snapshot.iterdir()}

    assert before == after


def test_duplicate_manifest_key(snapshot):
    path = snapshot / "manifest.json"

    original = path.read_text(encoding="utf-8")

    modified = original.replace(
        "{",
        '{"source": "fastf1",',
        1,
    )

    path.write_text(
        modified,
        encoding="utf-8",
    )

    with pytest.raises(
        FastF1RawValidationError,
        match="Duplicate JSON key",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "constant",
    [
        "NaN",
        "Infinity",
        "-Infinity",
    ],
)
def test_invalid_json_constants(
    snapshot,
    constant,
):
    path = snapshot / "manifest.json"

    original = path.read_text(encoding="utf-8")

    modified = original.replace(
        "{",
        '{"invalid_number": ' + constant + ",",
        1,
    )

    path.write_text(
        modified,
        encoding="utf-8",
    )

    with pytest.raises(
        FastF1RawValidationError,
        match="Invalid JSON constant",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "field,value",
    [
        ("laps", 1),
        ("telemetry", 0),
        ("weather", 1),
        ("messages", 1),
        ("round", 4.0),
        ("season", 2024.0),
    ],
)
def test_strict_request_metadata_types(
    snapshot,
    field,
    value,
):
    manifest = read_manifest(snapshot)

    manifest["request"][field] = value

    write_manifest(
        snapshot,
        manifest,
    )

    with pytest.raises(
        FastF1RawValidationError,
        match="Invalid request metadata type",
    ):
        FastF1RawValidator().validate(snapshot)


@pytest.mark.parametrize(
    "compression",
    [
        "snappy",
        "gzip",
        None,
    ],
)
def test_physical_compression_mismatch(
    snapshot,
    compression,
):
    path = snapshot / "laps.parquet"

    table = pd.read_parquet(path)

    table.to_parquet(
        path,
        engine="pyarrow",
        compression=compression,
        index=False,
    )

    manifest = read_manifest(snapshot)

    metadata = manifest["tables"]["laps"]

    metadata["size_bytes"] = path.stat().st_size
    metadata["sha256"] = calculate_sha256(path)

    write_manifest(
        snapshot,
        manifest,
    )

    with pytest.raises(
        FastF1RawValidationError,
        match="Parquet compression mismatch",
    ):
        FastF1RawValidator().validate(snapshot)


def test_physical_index_policy_mismatch(snapshot):
    path = snapshot / "laps.parquet"

    table = pd.read_parquet(path)

    table.to_parquet(
        path,
        engine="pyarrow",
        compression="zstd",
        index=True,
    )

    manifest = read_manifest(snapshot)

    metadata = manifest["tables"]["laps"]

    metadata["size_bytes"] = path.stat().st_size
    metadata["sha256"] = calculate_sha256(path)

    write_manifest(
        snapshot,
        manifest,
    )

    with pytest.raises(
        FastF1RawValidationError,
        match="Unexpected persisted index",
    ):
        FastF1RawValidator().validate(snapshot)


def test_physical_storage_verification_report(snapshot):
    report = FastF1RawValidator().validate(snapshot)

    for table in report["tables"].values():
        assert table["compression_verified"] is True
        assert table["index_policy_verified"] is True


def test_snapshot_directory_identity_mismatch(snapshot):
    renamed = snapshot.with_name("retrieved_20240408T000000000000Z")

    snapshot.rename(renamed)

    with pytest.raises(
        FastF1RawValidationError,
        match="acquisition directory identity mismatch",
    ):
        FastF1RawValidator().validate(renamed)


def test_snapshot_race_identity_mismatch(snapshot):
    wrong_parent = snapshot.parent.with_name("2024_5_race")

    snapshot.parent.rename(wrong_parent)

    relocated = wrong_parent / snapshot.name

    with pytest.raises(
        FastF1RawValidationError,
        match="race directory identity mismatch",
    ):
        FastF1RawValidator().validate(relocated)


def test_ingestion_single_pass_decoding(
    ingestor,
    session_data,
):
    with patch(
        "pandas.read_parquet",
        wraps=pd.read_parquet,
    ) as reader:
        saved = ingestor.save(session_data)

    assert saved.is_dir()

    assert reader.call_count == len(FASTF1_TABLE_FILES)


def test_ingestion_detects_value_corruption(
    ingestor,
    session_data,
    monkeypatch,
):
    from f1_rsai.data.ingestion.fastf1_raw import (
        FastF1RawIngestionError,
        FastF1RawIngestor,
    )

    original = FastF1RawIngestor._write_table

    def corrupting_write(table, output_path):
        if output_path.name == "laps.parquet":
            modified = table.copy()

            modified.loc[
                modified.index[0],
                "TyreLife",
            ] = 99.0

            return original(
                modified,
                output_path,
            )

        return original(
            table,
            output_path,
        )

    monkeypatch.setattr(
        FastF1RawIngestor,
        "_write_table",
        staticmethod(corrupting_write),
    )

    with pytest.raises(
        FastF1RawIngestionError,
        match="Exact DataFrame round-trip failed",
    ):
        ingestor.save(session_data)

    race_dir = ingestor.raw_dir / "2024_4_race"

    assert not any(path.is_dir() for path in race_dir.iterdir())
