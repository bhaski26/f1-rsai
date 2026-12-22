from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from pathlib import Path

from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
)

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

MAX_MANIFEST_BYTES = 16 * 1024 * 1024


class FastF1PublicationIdentityError(ValueError):
    """Raised when publication identity cannot be established."""


def validate_manifest_digest(value: str) -> str:
    """Validate a canonical SHA-256 digest."""

    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise FastF1PublicationIdentityError("Invalid publication manifest digest.")

    return value


def calculate_manifest_digest(
    manifest_path: Path | str,
) -> str:
    """Calculate the digest of the exact manifest bytes."""

    path = Path(manifest_path)

    ensure_safe_ancestry(path)
    ensure_regular_file(path)

    if path.name != "manifest.json":
        raise FastF1PublicationIdentityError("Publication identity requires manifest.json.")

    with path.open("rb") as stream:
        content = stream.read(MAX_MANIFEST_BYTES + 1)

    if not content:
        raise FastF1PublicationIdentityError("Publication manifest is empty.")

    if len(content) > MAX_MANIFEST_BYTES:
        raise FastF1PublicationIdentityError("Publication manifest exceeds the supported size.")

    return hashlib.sha256(content).hexdigest()


@dataclass(frozen=True, slots=True)
class FastF1PublicationIdentity:
    """Immutable content identity of a prepared publication."""

    manifest_sha256: str

    def __post_init__(self) -> None:
        validate_manifest_digest(self.manifest_sha256)

    @classmethod
    def from_directory(
        cls,
        directory: Path | str,
    ) -> FastF1PublicationIdentity:
        """Capture the identity of a staged or published snapshot."""

        path = Path(directory)

        ensure_safe_ancestry(path)

        if not path.is_dir():
            raise FastF1PublicationIdentityError("Publication directory does not exist.")

        return cls(manifest_sha256=calculate_manifest_digest(path / "manifest.json"))

    def matches(
        self,
        directory: Path | str,
    ) -> bool:
        """Compare a snapshot against the captured identity."""

        observed = self.from_directory(directory)

        return hmac.compare_digest(
            self.manifest_sha256,
            observed.manifest_sha256,
        )

    def verify(
        self,
        directory: Path | str,
    ) -> None:
        """Reject a publication with a different content identity."""

        if not self.matches(directory):
            raise FastF1PublicationIdentityError("Publication manifest digest mismatch.")
