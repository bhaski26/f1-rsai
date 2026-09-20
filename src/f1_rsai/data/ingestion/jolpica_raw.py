from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from f1_rsai.data.clients.jolpica import JolpicaClient


class JolpicaRawIngestor:
    """Download and persist versioned raw Jolpica API responses."""

    def __init__(
        self,
        client: JolpicaClient | None = None,
        raw_dir: Path | str = "data/raw/jolpica",
    ) -> None:
        self.client = client or JolpicaClient()
        self.raw_dir = Path(raw_dir)

    def fetch_and_save(
        self,
        endpoint: str,
        page_size: int = 100,
        params: dict[str, Any] | None = None,
    ) -> list[Path]:
        """Fetch all pages and save them under a timestamped acquisition."""

        pages = self.client.get_pages(
            endpoint=endpoint,
            page_size=page_size,
            params=params,
        )

        retrieved_at = datetime.now(timezone.utc)
        timestamp = retrieved_at.strftime("%Y%m%dT%H%M%S%fZ")

        safe_endpoint = endpoint.strip("/").replace("/", "_")

        acquisition_dir = (
            self.raw_dir
            / safe_endpoint
            / f"retrieved_{timestamp}"
        )

        acquisition_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        saved_paths: list[Path] = []

        for page_number, page in enumerate(pages, start=1):
            output_path = (
                acquisition_dir
                / f"page_{page_number:04d}.json"
            )

            payload = {
                "metadata": {
                    "source": "jolpica",
                    "endpoint": endpoint,
                    "page_number": page_number,
                    "page_size": page_size,
                    "retrieved_at": retrieved_at.isoformat(),
                },
                "data": page,
            }

            output_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

            saved_paths.append(output_path)

        return saved_paths