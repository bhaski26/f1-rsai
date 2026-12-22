from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

DEFAULT_BATCH_LOCK_TIMEOUT = 60.0
MAX_BATCH_LOCK_TIMEOUT = 86400.0


class FastF1BatchLockError(RuntimeError):
    """Raised when batch locking cannot proceed safely."""


class FastF1BatchLockTimeout(FastF1BatchLockError):
    """Raised when another batch holds the execution lock."""


class FastF1BatchLock:
    """Coordinate batch execution within one raw storage root."""

    def __init__(
        self,
        raw_dir: Path | str,
        *,
        timeout_seconds: float = DEFAULT_BATCH_LOCK_TIMEOUT,
    ) -> None:
        if type(timeout_seconds) not in (int, float):
            raise FastF1BatchLockError("Lock timeout must be numeric.")

        if not 0 < timeout_seconds <= MAX_BATCH_LOCK_TIMEOUT:
            raise FastF1BatchLockError("Lock timeout is outside the supported range.")

        if not math.isfinite(timeout_seconds):
            raise FastF1BatchLockError("Lock timeout must be finite.")

        self.raw_dir = normalize_directory_path(raw_dir)

        self.timeout_seconds = float(timeout_seconds)

        self.lock_path = self.raw_dir.parent / f".{self.raw_dir.name}.batch.lock"

    def _validate_lock_path(self) -> None:
        ensure_safe_ancestry(self.raw_dir)
        ensure_safe_ancestry(self.lock_path)

        if self.lock_path.exists():
            ensure_regular_file(self.lock_path)

        if self.raw_dir.exists() and not self.raw_dir.is_dir():
            raise FastF1BatchLockError("Raw storage path is not a directory.")

    @contextmanager
    def acquire(self) -> Iterator[None]:
        """Acquire exclusive batch execution access."""

        self._validate_lock_path()

        self.lock_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._validate_lock_path()

        lock = FileLock(
            str(self.lock_path),
            timeout=self.timeout_seconds,
        )

        try:
            lock.acquire()

        except Timeout as exc:
            raise FastF1BatchLockTimeout("Another batch is using this raw storage root.") from exc

        try:
            self._validate_lock_path()

            yield

        finally:
            lock.release()
