from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from f1_rsai.data.fastf1_publication_identity import (
    FastF1PublicationIdentity,
)
from f1_rsai.data.filesystem_safety import (
    ensure_safe_ancestry,
)


class FastF1PublicationBindingError(ValueError):
    """Raised when a publication binding is invalid."""


@dataclass(frozen=True, slots=True)
class FastF1PublicationBinding:
    """Bind a validated staged snapshot to its intended destination."""

    staging_directory: Path
    destination_directory: Path
    identity: FastF1PublicationIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.staging_directory, Path):
            raise FastF1PublicationBindingError("Invalid staging directory.")

        if not isinstance(self.destination_directory, Path):
            raise FastF1PublicationBindingError("Invalid destination directory.")

        if not isinstance(
            self.identity,
            FastF1PublicationIdentity,
        ):
            raise FastF1PublicationBindingError("Invalid publication identity.")

        if not self.staging_directory.is_absolute():
            raise FastF1PublicationBindingError("Staging directory must be absolute.")

        if not self.destination_directory.is_absolute():
            raise FastF1PublicationBindingError("Destination directory must be absolute.")

        if self.staging_directory.parent != self.destination_directory.parent:
            raise FastF1PublicationBindingError("Publication directories must share a parent.")

        if self.staging_directory == self.destination_directory:
            raise FastF1PublicationBindingError("Publication directories must be distinct.")

        destination_name = self.destination_directory.name

        if not destination_name.startswith("retrieved_"):
            raise FastF1PublicationBindingError("Invalid publication destination name.")

        if not self.staging_directory.name.startswith(f".{destination_name}_"):
            raise FastF1PublicationBindingError("Staging directory does not match destination.")

    @classmethod
    def capture(
        cls,
        staging_directory: Path,
        destination_directory: Path,
    ) -> FastF1PublicationBinding:
        """Capture a validated publication before its atomic rename."""

        ensure_safe_ancestry(staging_directory)
        ensure_safe_ancestry(destination_directory)

        if destination_directory.exists() or destination_directory.is_symlink():
            raise FastF1PublicationBindingError("Publication destination already exists.")

        identity = FastF1PublicationIdentity.from_directory(staging_directory)

        return cls(
            staging_directory=staging_directory,
            destination_directory=destination_directory,
            identity=identity,
        )

    def verify_staging(self) -> None:
        """Ensure the staged manifest has not changed."""

        self.identity.verify(self.staging_directory)

    def verify_publication(self) -> None:
        """Ensure the published manifest matches the prepared identity."""

        self.identity.verify(self.destination_directory)
