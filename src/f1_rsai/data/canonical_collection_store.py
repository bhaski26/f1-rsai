from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import cast

from filelock import FileLock

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionEntry,
    CanonicalCollectionError,
    CanonicalCollectionManifest,
    encode_collection_payload,
    validate_collection_digest,
)
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
    canonical_multi_race_fingerprint,
)

MAX_COLLECTION_MANIFEST_BYTES = 16 * 1024 * 1024


def _safe_path(path: Path) -> None:
    for component in (
        path,
        *path.parents,
    ):
        if component.is_symlink():
            raise CanonicalCollectionError("Symbolic links are not permitted.")

        if component.exists():
            attributes = getattr(
                component.lstat(),
                "st_file_attributes",
                0,
            )

            if attributes & 0x400:
                raise CanonicalCollectionError("Reparse points are not permitted.")


def _unique_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}

    for key, value in pairs:
        if key in result:
            raise CanonicalCollectionError("Duplicate collection JSON key.")

        result[key] = value

    return result


def _reject_constant(value: str) -> object:
    raise CanonicalCollectionError(f"Invalid collection JSON constant: {value}")


def decode_collection_manifest(
    data: bytes,
) -> CanonicalCollectionManifest:
    if not (0 < len(data) <= MAX_COLLECTION_MANIFEST_BYTES):
        raise CanonicalCollectionError("Invalid collection manifest size.")

    try:
        decoded: object = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )

        if not isinstance(decoded, dict):
            raise CanonicalCollectionError("Collection manifest must be an object.")

        payload = cast(
            dict[str, object],
            decoded,
        )

        raw_entries = cast(
            list[dict[str, object]],
            payload["entries"],
        )

        manifest = CanonicalCollectionManifest(
            acquisition_manifest_fingerprint=cast(
                str,
                payload["acquisition_manifest_fingerprint"],
            ),
            acquisition_dataset_fingerprint=cast(
                str,
                payload["acquisition_dataset_fingerprint"],
            ),
            canonical_dataset_fingerprint=cast(
                str,
                payload["canonical_dataset_fingerprint"],
            ),
            requested_races=cast(
                int,
                payload["requested_races"],
            ),
            entries=tuple(
                CanonicalCollectionEntry(
                    season=cast(
                        int,
                        item["season"],
                    ),
                    round_number=cast(
                        int,
                        item["round_number"],
                    ),
                    snapshot_manifest_sha256=cast(
                        str,
                        item["snapshot_manifest_sha256"],
                    ),
                    canonical_fingerprint=cast(
                        str,
                        item["canonical_fingerprint"],
                    ),
                    lap_count=cast(
                        int,
                        item["lap_count"],
                    ),
                    driver_count=cast(
                        int,
                        item["driver_count"],
                    ),
                )
                for item in raw_entries
            ),
        )

    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
    ) as exc:
        raise CanonicalCollectionError("Invalid collection manifest.") from exc

    if encode_collection_payload(manifest.payload()) != data:
        raise CanonicalCollectionError("Noncanonical collection manifest.")

    return manifest


class CanonicalCollectionStore:
    def __init__(
        self,
        directory: Path | str,
        canonical_store: CanonicalRaceStore,
    ) -> None:
        self.directory = Path(os.path.abspath(directory))

        self.canonical_store = canonical_store

        self.lock_path = self.directory / ".canonical-collections.lock"

    def path_for(
        self,
        fingerprint: str,
    ) -> Path:
        validate_collection_digest(fingerprint)

        return self.directory / f"{fingerprint}.json"

    def restore(
        self,
        manifest: CanonicalCollectionManifest,
    ) -> CanonicalMultiRaceDataset:
        datasets = []

        for entry in manifest.entries:
            dataset = self.canonical_store.load(entry.canonical_fingerprint)

            race = dataset.session.race

            if (
                race.season,
                race.round_number,
            ) != entry.race_key:
                raise CanonicalCollectionError("Stored collection race identity mismatch.")

            if dataset.lap_count != entry.lap_count or dataset.driver_count != entry.driver_count:
                raise CanonicalCollectionError("Stored collection inventory mismatch.")

            for record in dataset.records:
                if record.provenance.snapshot_manifest_sha256 != entry.snapshot_manifest_sha256:
                    raise CanonicalCollectionError("Stored snapshot provenance mismatch.")

            datasets.append(dataset)

        collection = CanonicalMultiRaceDataset(races=tuple(datasets))

        if canonical_multi_race_fingerprint(collection) != manifest.canonical_dataset_fingerprint:
            raise CanonicalCollectionError("Stored collection fingerprint mismatch.")

        return collection

    def load(
        self,
        fingerprint: str,
        *,
        verify_datasets: bool = True,
    ) -> CanonicalCollectionManifest:
        path = self.path_for(fingerprint)

        _safe_path(path)

        if not path.is_file():
            raise CanonicalCollectionError("Collection manifest does not exist.")

        stat = path.stat()

        if stat.st_nlink != 1:
            raise CanonicalCollectionError("Hard-linked manifest is not permitted.")

        if not (0 < stat.st_size <= MAX_COLLECTION_MANIFEST_BYTES):
            raise CanonicalCollectionError("Invalid collection manifest size.")

        with path.open("rb") as handle:
            data = handle.read(MAX_COLLECTION_MANIFEST_BYTES + 1)

        if hashlib.sha256(data).hexdigest() != fingerprint:
            raise CanonicalCollectionError("Collection manifest integrity failure.")

        manifest = decode_collection_manifest(data)

        if verify_datasets:
            self.restore(manifest)

        return manifest

    def save(
        self,
        manifest: CanonicalCollectionManifest,
    ) -> Path:
        self.restore(manifest)

        _safe_path(self.directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        _safe_path(self.directory)
        _safe_path(self.lock_path)

        destination = self.path_for(manifest.fingerprint)

        data = encode_collection_payload(manifest.payload())

        if len(data) > MAX_COLLECTION_MANIFEST_BYTES:
            raise CanonicalCollectionError("Collection manifest exceeds size limit.")

        with FileLock(
            str(self.lock_path),
            timeout=60,
        ):
            _safe_path(destination)

            if destination.exists():
                self.load(manifest.fingerprint)

                return destination

            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".collection-stage-",
                suffix=".tmp",
                dir=self.directory,
                delete=False,
            ) as handle:
                temporary = Path(handle.name)

                try:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                except OSError:
                    handle.close()
                    temporary.unlink(missing_ok=True)
                    raise

            try:
                if destination.exists():
                    raise CanonicalCollectionError("Collection destination already exists.")

                temporary.rename(destination)

            finally:
                temporary.unlink(missing_ok=True)

        self.load(manifest.fingerprint)

        return destination
