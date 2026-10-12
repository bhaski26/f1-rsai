from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from f1_rsai.data.canonical import CanonicalLapRecord, QualityFlag
from f1_rsai.data.time_parser import parse_lap_time_seconds
from f1_rsai.data.validation.jolpica_raw import JolpicaRawValidator


class CanonicalizationError(ValueError):
    """Raised when raw source data cannot be canonicalized safely."""


class JolpicaLapCanonicalizer:
    """Transform validated raw Jolpica lap acquisitions into canonical records."""

    def __init__(
        self,
        validator: JolpicaRawValidator | None = None,
    ) -> None:
        self.validator = validator or JolpicaRawValidator()

    def canonicalize(
        self,
        acquisition_dir: Path | str,
    ) -> list[CanonicalLapRecord]:
        """Read a versioned Jolpica acquisition and canonicalize its lap records."""

        acquisition_path = Path(acquisition_dir)
        self.validator.validate(acquisition_path)
        manifest_path = acquisition_path / "manifest.json"

        if not manifest_path.is_file():
            raise CanonicalizationError(f"Missing acquisition manifest: {manifest_path}")

        manifest = self._read_json(manifest_path)

        if manifest.get("source") != "jolpica":
            raise CanonicalizationError("Only Jolpica acquisitions are supported.")

        endpoint = manifest.get("endpoint", "")
        if not isinstance(endpoint, str) or not endpoint:
            raise CanonicalizationError("Manifest must contain a non-empty endpoint.")

        retrieved_at = self._parse_retrieved_at(manifest.get("retrieved_at"))

        records: list[CanonicalLapRecord] = []
        seen_keys: set[tuple[int, int, str, int]] = set()

        page_paths = sorted(acquisition_path.glob("page_*.json"))

        if not page_paths:
            raise CanonicalizationError(f"No raw pages found in {acquisition_path}")

        for page_path in page_paths:
            payload = self._read_json(page_path)
            page_metadata = payload.get("metadata")
            data = payload.get("data")

            if not isinstance(page_metadata, dict):
                raise CanonicalizationError(f"Missing page metadata: {page_path}")

            if not isinstance(data, dict):
                raise CanonicalizationError(f"Missing source data object: {page_path}")

            if page_metadata.get("endpoint") != endpoint:
                raise CanonicalizationError(f"Endpoint mismatch in {page_path}")

            mrdata = data.get("MRData")
            if not isinstance(mrdata, dict):
                raise CanonicalizationError(f"Missing MRData object: {page_path}")

            race_table = mrdata.get("RaceTable")
            if not isinstance(race_table, dict):
                raise CanonicalizationError(f"Missing RaceTable object: {page_path}")

            races = race_table.get("Races")
            if not isinstance(races, list):
                raise CanonicalizationError(f"Missing Races list: {page_path}")

            for race in races:
                if not isinstance(race, dict):
                    raise CanonicalizationError(f"Invalid race record in {page_path}")

                season = self._parse_integer(
                    race_table.get("season"),
                    "season",
                )
                round_number = self._parse_integer(
                    race_table.get("round"),
                    "round",
                )

                laps = race.get("Laps", [])
                if not isinstance(laps, list):
                    raise CanonicalizationError(f"Invalid Laps list in {page_path}")

                for lap in laps:
                    if not isinstance(lap, dict):
                        raise CanonicalizationError(f"Invalid lap record in {page_path}")

                    lap_number = self._parse_integer(
                        lap.get("number"),
                        "lap number",
                    )

                    timings = lap.get("Timings", [])
                    if not isinstance(timings, list):
                        raise CanonicalizationError(f"Invalid Timings list in {page_path}")

                    for timing in timings:
                        record = self._canonicalize_timing(
                            timing=timing,
                            season=season,
                            round_number=round_number,
                            lap_number=lap_number,
                            retrieved_at=retrieved_at,
                        )

                        key = (
                            record.season,
                            record.round,
                            record.driver_id,
                            record.lap_number,
                        )

                        if key in seen_keys:
                            raise CanonicalizationError(f"Duplicate canonical lap key: {key}")

                        seen_keys.add(key)
                        records.append(record)

        return records

    def _canonicalize_timing(
        self,
        timing: Any,
        season: int,
        round_number: int,
        lap_number: int,
        retrieved_at: datetime,
    ) -> CanonicalLapRecord:
        """Transform one source timing record."""

        if not isinstance(timing, dict):
            raise CanonicalizationError("Lap timing record must be a JSON object.")

        driver_id = timing.get("driverId")
        if not isinstance(driver_id, str) or not driver_id.strip():
            raise CanonicalizationError("Lap timing record has no valid driverId.")

        position = self._parse_optional_integer(
            timing.get("position"),
            "position",
        )

        try:
            lap_time_seconds = parse_lap_time_seconds(timing.get("time"))
        except (TypeError, ValueError) as exc:
            raise CanonicalizationError(
                f"Invalid lap time for {driver_id}, lap {lap_number}: " f"{timing.get('time')!r}"
            ) from exc

        missing_required_observation = lap_time_seconds is None or position is None

        quality_flag = QualityFlag.MISSING if missing_required_observation else QualityFlag.VALID

        source_record_id = f"{season}:{round_number}:{driver_id}:{lap_number}"

        return CanonicalLapRecord(
            season=season,
            round=round_number,
            driver_id=driver_id,
            lap_number=lap_number,
            lap_time_seconds=lap_time_seconds,
            position=position,
            source="jolpica",
            source_record_id=source_record_id,
            retrieved_at=retrieved_at,
            quality_flag=quality_flag,
        )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        """Read a JSON object from disk."""

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise CanonicalizationError(f"Could not read valid JSON from {path}") from exc

        if not isinstance(data, dict):
            raise CanonicalizationError(f"Expected a JSON object in {path}")

        return data

    @staticmethod
    def _parse_retrieved_at(value: Any) -> datetime:
        """Parse an acquisition timestamp and normalize it to UTC."""

        if not isinstance(value, str):
            raise CanonicalizationError("Manifest retrieved_at must be a string.")

        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise CanonicalizationError(
                "Manifest retrieved_at is not a valid ISO timestamp."
            ) from exc

        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise CanonicalizationError("Manifest retrieved_at must be timezone-aware.")

        return parsed.astimezone(UTC)

    @staticmethod
    def _parse_integer(value: Any, field_name: str) -> int:
        """Parse an integer without silently truncating numeric values."""

        if isinstance(value, bool):
            raise CanonicalizationError(f"{field_name} must be an integer.")

        if isinstance(value, int):
            return value

        if isinstance(value, str):
            try:
                return int(value)
            except ValueError as exc:
                raise CanonicalizationError(f"Invalid integer for {field_name}: {value!r}") from exc

        raise CanonicalizationError(f"Invalid integer for {field_name}: {value!r}")

    @classmethod
    def _parse_optional_integer(
        cls,
        value: Any,
        field_name: str,
    ) -> int | None:
        """Parse an optional integer, preserving missing values."""

        if value is None or value == "":
            return None

        return cls._parse_integer(value, field_name)
