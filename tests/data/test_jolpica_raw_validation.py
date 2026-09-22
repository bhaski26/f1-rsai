import json
from pathlib import Path

import pytest

from f1_rsai.data.validation.jolpica_raw import (
    JolpicaRawValidationError,
    JolpicaRawValidator,
)


def create_acquisition(
    tmp_path: Path,
    page_count: int = 2,
) -> Path:
    """Create a minimal valid raw acquisition for testing."""

    acquisition_dir = tmp_path / "retrieved_test"
    acquisition_dir.mkdir()

    manifest = {
        "source": "jolpica",
        "endpoint": "2024/4/laps",
        "retrieved_at": "2026-09-22T06:01:21+00:00",
        "request": {
            "page_size": 2,
            "params": {},
        },
        "pagination": {
            "pages_fetched": page_count,
            "reported_total": 4,
        },
    }

    (acquisition_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    for page_number in range(1, page_count + 1):
        payload = {
            "metadata": {
                "source": "jolpica",
                "endpoint": "2024/4/laps",
                "page_number": page_number,
                "page_size": 2,
                "retrieved_at": "2026-09-22T06:01:21+00:00",
            },
            "data": {
                "MRData": {
                    "offset": str((page_number - 1) * 2),
                    "limit": "2",
                    "total": "4",
                }
            },
        }

        (acquisition_dir / f"page_{page_number:04d}.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    return acquisition_dir


def test_valid_acquisition_passes(tmp_path: Path):
    """A structurally valid acquisition should pass."""

    acquisition_dir = create_acquisition(tmp_path)

    JolpicaRawValidator().validate(acquisition_dir)


def test_missing_manifest_fails(tmp_path: Path):
    """An acquisition without a manifest should fail."""

    acquisition_dir = create_acquisition(tmp_path)

    (acquisition_dir / "manifest.json").unlink()

    with pytest.raises(JolpicaRawValidationError, match="manifest"):
        JolpicaRawValidator().validate(acquisition_dir)


def test_page_count_mismatch_fails(tmp_path: Path):
    """Manifest page count must match files on disk."""

    acquisition_dir = create_acquisition(tmp_path)

    (acquisition_dir / "page_0002.json").unlink()

    with pytest.raises(
        JolpicaRawValidationError,
        match="Page count mismatch",
    ):
        JolpicaRawValidator().validate(acquisition_dir)


def test_missing_mrdata_fails(tmp_path: Path):
    """Each raw page must contain MRData."""

    acquisition_dir = create_acquisition(tmp_path)

    page_path = acquisition_dir / "page_0001.json"

    payload = json.loads(
        page_path.read_text(encoding="utf-8")
    )

    del payload["data"]["MRData"]

    page_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(
        JolpicaRawValidationError,
        match="MRData",
    ):
        JolpicaRawValidator().validate(acquisition_dir)

def test_pagination_offset_mismatch_fails(tmp_path: Path):
    """Pagination offsets must advance by the requested page size."""

    acquisition_dir = create_acquisition(tmp_path)

    page_path = acquisition_dir / "page_0002.json"

    payload = json.loads(
        page_path.read_text(encoding="utf-8")
    )

    payload["data"]["MRData"]["offset"] = "999"

    page_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(
        JolpicaRawValidationError,
        match="offset",
    ):
        JolpicaRawValidator().validate(acquisition_dir)

def test_pagination_limit_mismatch_fails(tmp_path: Path):
    """Every page must report the requested page size."""

    acquisition_dir = create_acquisition(tmp_path)

    page_path = acquisition_dir / "page_0001.json"

    payload = json.loads(
        page_path.read_text(encoding="utf-8")
    )

    payload["data"]["MRData"]["limit"] = "50"

    page_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(
        JolpicaRawValidationError,
        match="limit",
    ):
        JolpicaRawValidator().validate(acquisition_dir)

def test_pagination_total_mismatch_fails(tmp_path: Path):
    """Every page must report the same total."""

    acquisition_dir = create_acquisition(tmp_path)

    page_path = acquisition_dir / "page_0002.json"

    payload = json.loads(
        page_path.read_text(encoding="utf-8")
    )

    payload["data"]["MRData"]["total"] = "999"

    page_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(
        JolpicaRawValidationError,
        match="total",
    ):
        JolpicaRawValidator().validate(acquisition_dir)

def test_partial_final_page_passes(tmp_path: Path):
    """A final page may contain fewer records than the requested page size."""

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
            "pages_fetched": 10,
            "reported_total": 905,
        },
    }

    (acquisition_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    for page_number in range(1, 11):
        payload = {
            "metadata": {
                "source": "jolpica",
                "endpoint": "2024/4/laps",
                "page_number": page_number,
                "page_size": 100,
                "retrieved_at": "2026-09-22T06:01:21+00:00",
            },
            "data": {
                "MRData": {
                    "offset": str((page_number - 1) * 100),
                    "limit": "100",
                    "total": "905",
                }
            },
        }

        (acquisition_dir / f"page_{page_number:04d}.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    JolpicaRawValidator().validate(acquisition_dir)

