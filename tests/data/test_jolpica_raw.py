import json
from pathlib import Path

from f1_rsai.data.ingestion.jolpica_raw import JolpicaRawIngestor


class FakeJolpicaClient:
    """Minimal fake client for testing raw ingestion."""

    def get_pages(
        self,
        endpoint: str,
        page_size: int = 100,
        params=None,
    ):
        return [
            {
                "MRData": {
                    "offset": "0",
                    "limit": "2",
                    "total": "3",
                }
            },
            {
                "MRData": {
                    "offset": "2",
                    "limit": "2",
                    "total": "3",
                }
            },
        ]


def test_fetch_and_save_writes_versioned_raw_pages(tmp_path: Path):
    """Raw ingestion should persist pages under a timestamped acquisition."""

    ingestor = JolpicaRawIngestor(
        client=FakeJolpicaClient(),
        raw_dir=tmp_path,
    )

    paths = ingestor.fetch_and_save(
        endpoint="2024/4/laps",
        page_size=2,
    )

    assert len(paths) == 2

    assert paths[0].exists()
    assert paths[1].exists()

    assert paths[0].name == "page_0001.json"
    assert paths[1].name == "page_0002.json"

    assert paths[0].parent.parent.name == "2024_4_laps"
    assert paths[0].parent.name.startswith("retrieved_")


def test_fetch_and_save_creates_expected_structure(tmp_path: Path):
    """Saved files should contain metadata and the raw API response."""

    ingestor = JolpicaRawIngestor(
        client=FakeJolpicaClient(),
        raw_dir=tmp_path,
    )

    paths = ingestor.fetch_and_save(
        endpoint="2024/4/laps",
        page_size=2,
    )

    content = paths[0].read_text(encoding="utf-8")

    assert '"source": "jolpica"' in content
    assert '"endpoint": "2024/4/laps"' in content
    assert '"page_number": 1' in content
    assert '"MRData"' in content


def test_fetch_and_save_does_not_overwrite_previous_acquisition(
    tmp_path: Path,
):
    """Separate ingestion runs should create separate acquisition directories."""

    ingestor = JolpicaRawIngestor(
        client=FakeJolpicaClient(),
        raw_dir=tmp_path,
    )

    first_paths = ingestor.fetch_and_save(
        endpoint="2024/4/laps",
        page_size=2,
    )

    second_paths = ingestor.fetch_and_save(
        endpoint="2024/4/laps",
        page_size=2,
    )

    assert first_paths[0].parent != second_paths[0].parent

    assert first_paths[0].exists()
    assert second_paths[0].exists()

def test_fetch_and_save_writes_acquisition_manifest(tmp_path: Path):
    """Each acquisition should contain an auditable manifest."""

    ingestor = JolpicaRawIngestor(
        client=FakeJolpicaClient(),
        raw_dir=tmp_path,
    )

    paths = ingestor.fetch_and_save(
        endpoint="2024/4/laps",
        page_size=2,
        params={"example": "value"},
    )

    manifest_path = paths[0].parent / "manifest.json"

    assert manifest_path.exists()

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    assert manifest["source"] == "jolpica"
    assert manifest["endpoint"] == "2024/4/laps"

    assert manifest["request"]["page_size"] == 2
    assert manifest["request"]["params"] == {
        "example": "value",
    }

    assert manifest["pagination"]["pages_fetched"] == 2
    assert manifest["pagination"]["reported_total"] == 3

    assert "retrieved_at" in manifest