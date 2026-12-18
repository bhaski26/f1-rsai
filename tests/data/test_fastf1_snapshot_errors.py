from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_snapshot_acquisition import (
    FastF1SnapshotAcquisition,
    FastF1SnapshotAcquisitionError,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    FastF1SnapshotCatalog,
    FastF1SnapshotCatalogError,
    SnapshotSelection,
    SnapshotSelectionMode,
)
from f1_rsai.data.fastf1_snapshot_errors import (
    FastF1SnapshotIdentityError,
    FastF1SnapshotMissingError,
    FastF1SnapshotRequestError,
    FastF1SnapshotSelectionError,
    FastF1SnapshotStorageError,
)


@pytest.fixture
def catalog(tmp_path):
    return FastF1SnapshotCatalog(tmp_path / "raw")


@pytest.fixture
def published(catalog):
    directory = catalog.race_directory(2024, 4) / "retrieved_20260401T120000000000Z"

    directory.mkdir(parents=True)

    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    return catalog.select(2024, 4)


@pytest.mark.parametrize(
    "error_type",
    [
        FastF1SnapshotMissingError,
        FastF1SnapshotSelectionError,
        FastF1SnapshotStorageError,
    ],
)
def test_catalog_exception_compatibility(error_type):
    assert issubclass(
        error_type,
        FastF1SnapshotCatalogError,
    )


@pytest.mark.parametrize(
    "error_type",
    [
        FastF1SnapshotIdentityError,
        FastF1SnapshotRequestError,
    ],
)
def test_acquisition_exception_compatibility(error_type):
    assert issubclass(
        error_type,
        FastF1SnapshotAcquisitionError,
    )


def test_missing_race(catalog):
    with pytest.raises(FastF1SnapshotMissingError):
        catalog.select(2024, 4)


def test_missing_exact_timestamp(catalog, published):
    selection = SnapshotSelection(
        mode=SnapshotSelectionMode.EXACT,
        timestamp=datetime(2026, 4, 2, tzinfo=UTC),
    )

    with pytest.raises(FastF1SnapshotMissingError):
        catalog.select(
            2024,
            4,
            selection,
        )


def test_missing_as_of_timestamp(catalog, published):
    selection = SnapshotSelection(
        mode=SnapshotSelectionMode.AS_OF,
        timestamp=datetime(2026, 3, 31, tzinfo=UTC),
    )

    with pytest.raises(FastF1SnapshotMissingError):
        catalog.select(
            2024,
            4,
            selection,
        )


def test_invalid_selection(catalog):
    with pytest.raises(FastF1SnapshotSelectionError):
        catalog.select(2024, 4, {})


def test_invalid_timestamp():
    with pytest.raises(FastF1SnapshotSelectionError):
        SnapshotSelection(
            mode=SnapshotSelectionMode.EXACT,
            timestamp=None,
        )


def test_invalid_storage_structure(catalog):
    directory = catalog.race_directory(2024, 4)

    directory.parent.mkdir(parents=True)
    directory.write_text("invalid", encoding="utf-8")

    with pytest.raises(FastF1SnapshotStorageError):
        catalog.discover(2024, 4)


def test_missing_manifest(catalog):
    directory = catalog.race_directory(2024, 4) / "retrieved_20260401T120000000000Z"

    directory.mkdir(parents=True)

    with pytest.raises(FastF1SnapshotStorageError):
        catalog.discover(2024, 4)


def test_missing_error_preserved_as_cause(tmp_path):
    loader = Mock()

    acquisition = FastF1SnapshotAcquisition(
        tmp_path,
        loader=loader,
    )

    with pytest.raises(FastF1SnapshotAcquisitionError) as exc_info:
        acquisition.acquire(FastF1SessionRequest(2024, 4))

    assert isinstance(
        exc_info.value.__cause__,
        FastF1SnapshotMissingError,
    )

    loader.assert_not_called()


def test_invalid_request(tmp_path):
    loader = Mock()

    acquisition = FastF1SnapshotAcquisition(
        tmp_path,
        loader=loader,
    )

    with pytest.raises(FastF1SnapshotRequestError):
        acquisition.acquire(None)

    loader.assert_not_called()


def test_invalid_loaded_data(catalog, published):
    loader = Mock(return_value=None)

    acquisition = FastF1SnapshotAcquisition(
        catalog.raw_dir,
        loader=loader,
    )

    with pytest.raises(FastF1SnapshotIdentityError):
        acquisition.acquire(FastF1SessionRequest(2024, 4))


def test_exact_replay_selects_once(
    catalog,
    published,
    monkeypatch,
):
    request = FastF1SessionRequest(2024, 4)

    loader = Mock()

    acquisition = FastF1SnapshotAcquisition(
        catalog.raw_dir,
        loader=loader,
    )

    select = Mock(return_value=published)

    monkeypatch.setattr(
        acquisition.catalog,
        "select",
        select,
    )

    validator = Mock()

    monkeypatch.setattr(
        acquisition,
        "_validate_identity",
        validator,
    )

    result = acquisition.acquire_exact(published)

    assert result.reference == published
    assert result.data is loader.return_value

    select.assert_called_once()
    loader.assert_called_once_with(published.directory)

    validator.assert_called_once_with(
        request,
        published,
        loader.return_value,
    )
