from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JolpicaRawValidationError(ValueError):
    """Raised when a raw Jolpica acquisition is structurally invalid."""


class JolpicaRawValidator:
    """Validate the structure and pagination of a Jolpica raw acquisition."""

    def validate(self, acquisition_dir: Path | str) -> None:
        """Validate one versioned Jolpica acquisition."""

        acquisition_path = Path(acquisition_dir)

        if not acquisition_path.is_dir():
            raise JolpicaRawValidationError(
                f"Acquisition directory does not exist: {acquisition_path}"
            )

        manifest_path = acquisition_path / "manifest.json"

        if not manifest_path.is_file():
            raise JolpicaRawValidationError(
                f"Missing acquisition manifest: {manifest_path}"
            )

        manifest = self._read_json(manifest_path)

        self._validate_manifest(manifest)

        page_paths = sorted(acquisition_path.glob("page_*.json"))

        expected_pages = manifest["pagination"]["pages_fetched"]

        if len(page_paths) != expected_pages:
            raise JolpicaRawValidationError(
                "Page count mismatch: "
                f"manifest expects {expected_pages}, "
                f"but found {len(page_paths)}."
            )

        expected_page_size = manifest["request"]["page_size"]
        expected_total = manifest["pagination"]["reported_total"]

        for expected_page_number, page_path in enumerate(
            page_paths,
            start=1,
        ):
            self._validate_page(
                page_path=page_path,
                expected_page_number=expected_page_number,
                manifest=manifest,
                expected_page_size=expected_page_size,
                expected_total=expected_total,
            )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        """Read a JSON object from disk."""

        try:
            data = json.loads(
                path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise JolpicaRawValidationError(
                f"Invalid JSON: {path}"
            ) from exc

        if not isinstance(data, dict):
            raise JolpicaRawValidationError(
                f"Expected JSON object: {path}"
            )

        return data

    @staticmethod
    def _validate_manifest(
        manifest: dict[str, Any],
    ) -> None:
        """Validate required manifest fields."""

        required_fields = {
            "source",
            "endpoint",
            "retrieved_at",
            "request",
            "pagination",
        }

        missing_fields = required_fields - manifest.keys()

        if missing_fields:
            raise JolpicaRawValidationError(
                "Manifest missing required fields: "
                + ", ".join(sorted(missing_fields))
            )

        if manifest["source"] != "jolpica":
            raise JolpicaRawValidationError(
                "Manifest source must be 'jolpica'."
            )

    def _validate_page(
        self,
        page_path: Path,
        expected_page_number: int,
        manifest: dict[str, Any],
        expected_page_size: int,
        expected_total: int,
    ) -> None:
        """Validate one raw API page."""

        payload = self._read_json(page_path)

        metadata = payload.get("metadata")
        data = payload.get("data")

        if not isinstance(metadata, dict):
            raise JolpicaRawValidationError(
                f"Missing or invalid metadata: {page_path}"
            )

        if not isinstance(data, dict):
            raise JolpicaRawValidationError(
                f"Missing or invalid data object: {page_path}"
            )

        if metadata.get("source") != "jolpica":
            raise JolpicaRawValidationError(
                f"Invalid source metadata: {page_path}"
            )

        if metadata.get("endpoint") != manifest["endpoint"]:
            raise JolpicaRawValidationError(
                f"Endpoint mismatch: {page_path}"
            )

        if metadata.get("page_number") != expected_page_number:
            raise JolpicaRawValidationError(
                f"Page numbering mismatch: {page_path}"
            )

        mrdata = data.get("MRData")

        if not isinstance(mrdata, dict):
            raise JolpicaRawValidationError(
                f"Missing MRData object: {page_path}"
            )

        if "offset" not in mrdata:
            raise JolpicaRawValidationError(
                f"Missing pagination offset: {page_path}"
            )

        if "limit" not in mrdata:
            raise JolpicaRawValidationError(
                f"Missing pagination limit: {page_path}"
            )

        if "total" not in mrdata:
            raise JolpicaRawValidationError(
                f"Missing pagination total: {page_path}"
            )

        try:
            offset = int(mrdata["offset"])
            limit = int(mrdata["limit"])
            total = int(mrdata["total"])
        except (TypeError, ValueError) as exc:
            raise JolpicaRawValidationError(
                f"Invalid pagination values: {page_path}"
            ) from exc

        expected_offset = (expected_page_number - 1) * expected_page_size

        if offset != expected_offset:
            raise JolpicaRawValidationError(
                f"Pagination offset mismatch: {page_path}; "
                f"expected {expected_offset}, found {offset}."
            )

        if limit != expected_page_size:
            raise JolpicaRawValidationError(
                f"Pagination limit mismatch: {page_path}; "
                f"expected {expected_page_size}, found {limit}."
            )

        if total != expected_total:
            raise JolpicaRawValidationError(
                f"Pagination total mismatch: {page_path}; "
                f"expected {expected_total}, found {total}."
            )