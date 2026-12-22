from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path

from filelock import FileLock, Timeout

from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
)
from f1_rsai.data.fastf1_batch_manifest_codec import (
    MAX_BATCH_MANIFEST_BYTES,
    decode_batch_manifest,
    encode_batch_manifest,
)
from f1_rsai.data.fastf1_publication_identity import (
    validate_manifest_digest,
)
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

DEFAULT_MANIFEST_LOCK_TIMEOUT_SECONDS = 60.0

MAX_MANIFEST_LOCK_TIMEOUT_SECONDS = 86400.0


class FastF1BatchManifestStoreError(RuntimeError):
    """Raised when manifest storage or retrieval fails."""


class FastF1BatchManifestNotFound(FastF1BatchManifestStoreError):
    """Raised when a requested manifest does not exist."""


class FastF1BatchManifestStore:
    """Content-addressed storage for immutable batch manifests."""

    def __init__(
        self,
        directory: Path | str,
        *,
        lock_timeout_seconds: float = (DEFAULT_MANIFEST_LOCK_TIMEOUT_SECONDS),
    ) -> None:
        if (
            type(lock_timeout_seconds) not in (int, float)
            or not math.isfinite(lock_timeout_seconds)
            or not (0 < lock_timeout_seconds <= MAX_MANIFEST_LOCK_TIMEOUT_SECONDS)
        ):
            raise FastF1BatchManifestStoreError("Invalid manifest lock timeout.")

        self.directory = normalize_directory_path(directory)

        self.lock_timeout_seconds = float(lock_timeout_seconds)

        self.lock_path = self.directory / ".manifest-store.lock"

    def _prepare_directory(self) -> None:
        ensure_safe_ancestry(self.directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        ensure_safe_ancestry(self.directory)

        if not self.directory.is_dir():
            raise FastF1BatchManifestStoreError("Manifest store is not a directory.")

        ensure_safe_ancestry(self.lock_path)

        if self.lock_path.exists():
            ensure_regular_file(self.lock_path)

    def path_for(
        self,
        fingerprint: str,
    ) -> Path:
        """Return the canonical path for a manifest fingerprint."""

        try:
            validate_manifest_digest(fingerprint)

        except (TypeError, ValueError) as error:
            raise FastF1BatchManifestStoreError("Invalid batch manifest fingerprint.") from error

        return self.directory / f"{fingerprint}.json"

    @staticmethod
    def _read_bytes(path: Path) -> bytes:
        ensure_safe_ancestry(path)

        if not path.exists():
            raise FastF1BatchManifestNotFound(f"Batch manifest not found: {path.name}")

        ensure_regular_file(path)

        with path.open("rb") as stream:
            encoded = stream.read(MAX_BATCH_MANIFEST_BYTES + 1)

        if len(encoded) > MAX_BATCH_MANIFEST_BYTES:
            raise FastF1BatchManifestStoreError("Stored manifest exceeds the size limit.")

        if not encoded:
            raise FastF1BatchManifestStoreError("Stored manifest is empty.")

        return encoded

    @staticmethod
    def _verify_digest(
        encoded: bytes,
        fingerprint: str,
    ) -> None:
        actual = hashlib.sha256(encoded).hexdigest()

        if actual != fingerprint:
            raise FastF1BatchManifestStoreError("Stored manifest fingerprint mismatch.")

    def _load_path(
        self,
        path: Path,
        fingerprint: str,
    ) -> FastF1BatchManifest:
        encoded = self._read_bytes(path)

        self._verify_digest(
            encoded,
            fingerprint,
        )

        manifest = decode_batch_manifest(encoded)

        if manifest.fingerprint != fingerprint:
            raise FastF1BatchManifestStoreError("Decoded manifest fingerprint mismatch.")

        return manifest

    def load(
        self,
        fingerprint: str,
        *,
        verify_publications: bool = False,
    ) -> FastF1BatchManifest:
        """Load a manifest and optionally verify snapshot identities."""

        if type(verify_publications) is not bool:
            raise FastF1BatchManifestStoreError("Publication verification flag must be boolean.")

        path = self.path_for(fingerprint)

        try:
            manifest = self._load_path(
                path,
                fingerprint,
            )

            if verify_publications:
                manifest.verify_publications()

            return manifest

        except FastF1BatchManifestStoreError:
            raise

        except (OSError, ValueError) as error:
            raise FastF1BatchManifestStoreError("Cannot load batch manifest.") from error

    def _publish(
        self,
        destination: Path,
        encoded: bytes,
        fingerprint: str,
    ) -> None:
        """Publish complete bytes while holding the store lock."""

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".manifest-",
                suffix=".tmp",
                dir=self.directory,
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)

                stream.write(encoded)
                stream.flush()

                os.fsync(stream.fileno())

            ensure_safe_ancestry(temporary_path)
            ensure_regular_file(temporary_path)

            staged = self._read_bytes(temporary_path)

            self._verify_digest(
                staged,
                fingerprint,
            )

            if staged != encoded:
                raise FastF1BatchManifestStoreError("Staged manifest bytes changed.")

            decode_batch_manifest(staged)

            ensure_safe_ancestry(destination)

            if destination.exists():
                raise FastF1BatchManifestStoreError("Manifest destination already exists.")

            temporary_path.rename(destination)

            temporary_path = None

        except BaseException as error:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)

                except OSError as cleanup_error:
                    error.add_note("Manifest staging cleanup failed: " f"{cleanup_error}")

            raise

    def save(
        self,
        manifest: FastF1BatchManifest,
        *,
        verify_publications: bool = True,
    ) -> Path:
        """Save an immutable manifest or reuse identical stored bytes."""

        if type(verify_publications) is not bool:
            raise FastF1BatchManifestStoreError("Publication verification flag must be boolean.")

        try:
            encoded = encode_batch_manifest(manifest)

            fingerprint = manifest.fingerprint

            self._verify_digest(
                encoded,
                fingerprint,
            )

            destination = self.path_for(fingerprint)

            self._prepare_directory()

            lock = FileLock(
                str(self.lock_path),
                timeout=self.lock_timeout_seconds,
            )

            with lock:
                ensure_safe_ancestry(destination)

                if verify_publications:
                    manifest.verify_publications()

                if destination.exists():
                    existing = self._load_path(
                        destination,
                        fingerprint,
                    )

                    if existing != manifest:
                        raise FastF1BatchManifestStoreError("Existing manifest content conflicts.")

                    return destination

                self._publish(
                    destination,
                    encoded,
                    fingerprint,
                )

                persisted = self._load_path(
                    destination,
                    fingerprint,
                )

                if persisted != manifest:
                    raise FastF1BatchManifestStoreError("Published manifest differs from input.")

                return destination

        except FastF1BatchManifestStoreError:
            raise

        except Timeout as error:
            raise FastF1BatchManifestStoreError("Manifest store lock timed out.") from error

        except (OSError, ValueError) as error:
            raise FastF1BatchManifestStoreError("Cannot save batch manifest.") from error
