"""Scalable historical archive indexing and bounded dataset residency."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from f1_rsai.dashboard.dashboard_contract import DashboardError
from f1_rsai.data.canonical_race_dataset import (
    CanonicalRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalRaceDatasetNotFound,
    CanonicalRaceStore,
    CanonicalRaceStoreError,
)

DEFAULT_MAX_RESIDENT_DATASETS = 4

DEFAULT_MAX_RESIDENT_ENCODED_BYTES = 64 * 1024 * 1024

ArtifactSignature = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ArchiveStatistics:
    """Archive index and dataset residency statistics."""

    indexed_datasets: int
    rejected_artifacts: int
    resident_datasets: int
    resident_encoded_bytes: int
    max_resident_datasets: int
    max_resident_encoded_bytes: int
    directory_scans: int
    targeted_lookups: int
    validation_attempts: int
    resident_hits: int
    hydrations: int
    evictions: int


@dataclass(frozen=True, slots=True)
class _ArchiveEntry:
    """Validated metadata without retaining the full dataset."""

    signature: ArtifactSignature
    summary: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _RejectedEntry:
    """Rejected artifact and optional stable rejection signature."""

    signature: ArtifactSignature | None
    diagnostic: dict[str, Any]


def artifact_signature(
    path: Path,
) -> ArtifactSignature:
    """Capture file identity, size and modification metadata."""

    metadata = path.lstat()

    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
        int(
            getattr(
                metadata,
                "st_file_attributes",
                0,
            )
        ),
    )


def summarize_dataset(
    digest: str,
    dataset: CanonicalRaceDataset,
    file_bytes: int,
) -> dict[str, Any]:
    """Project existing canonical evidence into catalog metadata."""

    metadata = dataset.metadata

    scheduled_laps = metadata.scheduled_laps or dataset.maximum_lap_number or None

    return {
        "digest": digest,
        "session_key": dataset.session.session_key,
        "season": dataset.session.race.season,
        "round_number": (dataset.session.race.round_number),
        "session_type": (dataset.session.session_type.value),
        "event_name": metadata.event_name,
        "session_name": metadata.session_name,
        "circuit_name": metadata.circuit_name,
        "circuit_id": metadata.circuit_id,
        "country": metadata.country,
        "scheduled_at": (
            None if metadata.scheduled_at is None else metadata.scheduled_at.isoformat()
        ),
        "scheduled_laps": scheduled_laps,
        "source": metadata.provenance.source,
        "provider_version": (metadata.provenance.provider_version),
        "snapshot_manifest_sha256": (metadata.provenance.snapshot_manifest_sha256),
        "cache_status": "validated_canonical_v3",
        "file_bytes": file_bytes,
        "counts": {
            "drivers": len(dataset.drivers),
            "laps": len(dataset.laps),
            "tyre_stints": len(dataset.tyre_stints),
            "pit_stops": len(dataset.pit_stops),
            "weather": len(dataset.weather),
            "race_control": len(dataset.race_control_events),
            "results": len(dataset.results),
        },
        "capabilities": {
            "lap_timing": len(dataset.laps) > 0,
            "sector_timing": any(lap.sector_1_seconds is not None for lap in dataset.laps),
            "tyre_stints": len(dataset.tyre_stints) > 0,
            "pit_stops": len(dataset.pit_stops) > 0,
            "weather": len(dataset.weather) > 0,
            "race_control": len(dataset.race_control_events) > 0,
            "car_telemetry": False,
            "circuit_geometry": False,
            "historical_replay": len(dataset.laps) > 0,
            "counterfactual_research": (len(dataset.laps) > 0 and len(dataset.drivers) >= 2),
        },
    }


class HistoricalArchiveIndex:
    """Maintain validated summaries and bounded full datasets.

    Access must be serialized by the owning historical library.

    The encoded-byte budget is a retention proxy, not a measurement
    of Python object memory or process working-set memory.
    """

    def __init__(
        self,
        directory: Path,
        *,
        max_resident_datasets: int = (DEFAULT_MAX_RESIDENT_DATASETS),
        max_resident_encoded_bytes: int = (DEFAULT_MAX_RESIDENT_ENCODED_BYTES),
    ) -> None:
        if type(max_resident_datasets) is not int or max_resident_datasets < 1:
            raise ValueError("Resident dataset capacity must " "be a positive integer.")

        if type(max_resident_encoded_bytes) is not int or max_resident_encoded_bytes < 1:
            raise ValueError("Resident encoded-byte capacity must " "be a positive integer.")

        store = CanonicalRaceStore(directory)

        self.directory = store.directory

        self._max_resident_datasets = max_resident_datasets

        self._max_resident_encoded_bytes = max_resident_encoded_bytes

        self._entries: dict[
            str,
            _ArchiveEntry,
        ] = {}

        self._rejections: dict[
            str,
            _RejectedEntry,
        ] = {}

        self._resident: OrderedDict[
            str,
            tuple[
                CanonicalRaceDataset,
                int,
            ],
        ] = OrderedDict()

        self._resident_bytes = 0

        self._directory_scans = 0
        self._targeted_lookups = 0
        self._validation_attempts = 0
        self._resident_hits = 0
        self._hydrations = 0
        self._evictions = 0

    def _open_store(self) -> CanonicalRaceStore:
        """Recheck directory safety before filesystem operations."""

        try:
            return CanonicalRaceStore(self.directory)

        except (OSError, ValueError) as error:
            raise DashboardError("Historical library directory " "is unavailable.") from error

    def _drop_resident(
        self,
        digest: str,
    ) -> None:
        entry = self._resident.pop(
            digest,
            None,
        )

        if entry is not None:
            self._resident_bytes -= entry[1]

    def _forget(
        self,
        digest: str,
    ) -> bool:
        """Remove all archive state for one digest."""

        previous = self._entries.pop(
            digest,
            None,
        )

        self._rejections.pop(
            digest,
            None,
        )

        self._drop_resident(digest)

        return previous is not None

    def _retain(
        self,
        digest: str,
        dataset: CanonicalRaceDataset,
        encoded_bytes: int,
    ) -> None:
        """Retain a dataset only within both residency limits."""

        self._drop_resident(digest)

        if encoded_bytes > self._max_resident_encoded_bytes:
            return

        while (
            len(self._resident) >= self._max_resident_datasets
            or self._resident_bytes + encoded_bytes > self._max_resident_encoded_bytes
        ):
            _, removed = self._resident.popitem(last=False)

            self._resident_bytes -= removed[1]

            self._evictions += 1

        self._resident[digest] = (
            dataset,
            encoded_bytes,
        )

        self._resident_bytes += encoded_bytes

    def _reject(
        self,
        path: Path,
        reason: str,
        signature: ArtifactSignature | None = None,
    ) -> bool:
        """Record rejection and remove any prior trusted state."""

        digest = path.stem

        previously_valid = self._forget(digest)

        self._rejections[digest] = _RejectedEntry(
            signature=signature,
            diagnostic={
                "file": path.name,
                "digest": digest,
                "reason": reason,
                "expected_schema_version": (CANONICAL_SCHEMA_VERSION),
            },
        )

        return previously_valid

    def _inspect(
        self,
        store: CanonicalRaceStore,
        path: Path,
        *,
        requested: bool,
    ) -> tuple[
        CanonicalRaceDataset | None,
        bool,
    ]:
        """Inspect one artifact and report cache invalidation."""

        digest = path.stem

        previous = self._entries.get(digest)

        try:
            signature = artifact_signature(path)

        except FileNotFoundError:
            return (
                None,
                self._forget(digest),
            )

        except OSError:
            invalidated = self._reject(
                path,
                "Unable to inspect canonical artifact.",
            )

            return None, invalidated

        unchanged = previous is not None and previous.signature == signature

        if unchanged:
            if not requested:
                return None, False

            resident = self._resident.get(digest)

            if resident is not None:
                self._resident_hits += 1

                self._resident.move_to_end(digest)

                return resident[0], False

            self._hydrations += 1

        rejection = self._rejections.get(digest)

        if rejection is not None and rejection.signature == signature:
            return None, False

        invalidated = previous is not None and not unchanged

        if invalidated:
            self._forget(digest)

        self._validation_attempts += 1

        try:
            dataset = store.load(digest)

            # Protect against changes while decoding.
            if artifact_signature(path) != signature:
                removed = self._reject(
                    path,
                    "Artifact changed during validation.",
                )

                return (
                    None,
                    invalidated or removed,
                )

        except CanonicalRaceStoreError as error:
            # Stable format or digest failures may be reused.
            # Transient filesystem failures must be retried.
            stable = error.__cause__ is None and not isinstance(
                error,
                CanonicalRaceDatasetNotFound,
            )

            removed = self._reject(
                path,
                str(error),
                signature if stable else None,
            )

            return (
                None,
                invalidated or removed,
            )

        except FileNotFoundError:
            removed = self._forget(digest)

            return (
                None,
                invalidated or removed,
            )

        except (OSError, ValueError):
            removed = self._reject(
                path,
                "Unable to validate canonical artifact.",
            )

            return (
                None,
                invalidated or removed,
            )

        self._entries[digest] = _ArchiveEntry(
            signature=signature,
            summary=summarize_dataset(
                digest,
                dataset,
                signature[4],
            ),
        )

        self._rejections.pop(
            digest,
            None,
        )

        self._retain(
            digest,
            dataset,
            signature[4],
        )

        return (
            dataset if requested else None,
            invalidated,
        )

    def refresh(self) -> set[str]:
        """Refresh the complete lightweight archive index."""

        store = self._open_store()

        self._directory_scans += 1

        try:
            paths = sorted(path for path in self.directory.iterdir() if path.suffix == ".json")

        except FileNotFoundError:
            paths = []

        except OSError as error:
            raise DashboardError("Unable to enumerate historical archive.") from error

        visible = {path.stem for path in paths}

        known = set(self._entries) | set(self._rejections)

        invalidated: set[str] = set()

        for digest in known - visible:
            if self._forget(digest):
                invalidated.add(digest)

        for path in paths:
            _, changed = self._inspect(
                store,
                path,
                requested=False,
            )

            if changed:
                invalidated.add(path.stem)

        return invalidated

    def lookup(
        self,
        digest: str,
    ) -> tuple[
        CanonicalRaceDataset | None,
        bool,
    ]:
        """Validate and retrieve only the requested archive file."""

        self._targeted_lookups += 1

        store = self._open_store()

        try:
            path = store.path_for(digest)

        except CanonicalRaceStoreError:
            return None, False

        return self._inspect(
            store,
            path,
            requested=True,
        )

    def is_valid(
        self,
        digest: str,
    ) -> bool:
        """Return whether a digest remains in the validated index.

        This method only checks index membership. Filesystem
        validation occurs through lookup() or refresh().
        """

        return digest in self._entries

    def catalog_payload(
        self,
    ) -> dict[str, Any]:
        """Construct an independently owned metadata-only catalog."""

        sessions = sorted(
            (deepcopy(entry.summary) for entry in self._entries.values()),
            key=lambda item: (
                item["season"],
                item["round_number"],
                item["session_type"],
                item["digest"],
            ),
            reverse=True,
        )

        seasons = sorted(
            {item["season"] for item in sessions},
            reverse=True,
        )

        rejected = [
            deepcopy(self._rejections[digest].diagnostic) for digest in sorted(self._rejections)
        ]

        return {
            "schema_version": "1.0.0",
            "deployment_authorized": False,
            "source_mode": "historical_replay",
            "canonical_schema_version": (CANONICAL_SCHEMA_VERSION),
            "canonical_dir": self.directory.name,
            "seasons": seasons,
            "sessions": sessions,
            "rejected_artifacts": rejected,
        }

    def statistics(self) -> ArchiveStatistics:
        """Return archive residency and validation statistics."""

        return ArchiveStatistics(
            indexed_datasets=len(self._entries),
            rejected_artifacts=len(self._rejections),
            resident_datasets=len(self._resident),
            resident_encoded_bytes=(self._resident_bytes),
            max_resident_datasets=(self._max_resident_datasets),
            max_resident_encoded_bytes=(self._max_resident_encoded_bytes),
            directory_scans=self._directory_scans,
            targeted_lookups=self._targeted_lookups,
            validation_attempts=(self._validation_attempts),
            resident_hits=self._resident_hits,
            hydrations=self._hydrations,
            evictions=self._evictions,
        )
