from __future__ import annotations


class FastF1SnapshotCatalogError(RuntimeError):
    """Raised when snapshot discovery or selection fails."""


class FastF1SnapshotMissingError(FastF1SnapshotCatalogError):
    """No snapshot satisfies the requested selection."""


class FastF1SnapshotSelectionError(FastF1SnapshotCatalogError):
    """The requested snapshot selection policy is invalid."""


class FastF1SnapshotStorageError(FastF1SnapshotCatalogError):
    """Snapshot storage is unavailable or unsafe."""


class FastF1SnapshotAcquisitionError(RuntimeError):
    """Raised when offline snapshot acquisition fails."""


class FastF1SnapshotIdentityError(FastF1SnapshotAcquisitionError):
    """Snapshot contents do not match the requested identity."""


class FastF1SnapshotRequestError(FastF1SnapshotAcquisitionError):
    """The historical acquisition request is invalid."""
