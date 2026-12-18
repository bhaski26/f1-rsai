from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import TIMEOUT_MAX, Lock
from time import monotonic

import fastf1
from filelock import FileLock, Timeout

from f1_rsai.data.fastf1_cache_cleanup import (
    CacheCleanupPlan,
    CacheFileKind,
    build_cleanup_plan,
)
from f1_rsai.data.fastf1_cache_execution import (
    CacheExecutionResult,
    execute_cleanup_plan,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_lifecycle import (
    PROVIDER_HEALTH,
    LifecycleFailureKind,
    protected_cleanup,
    record_lifecycle_failure,
)
from f1_rsai.data.fastf1_provider_state import FastF1ProviderStateManager
from f1_rsai.data.filesystem_safety import (
    FilesystemSafetyError,
    ensure_regular_file,
    ensure_safe_ancestry,
    is_link_or_reparse_point,
)

_PROVIDER_LOCK = Lock()

CACHE_OWNERSHIP_FILENAME = ".f1-rsai-cache-owner"

CACHE_OWNERSHIP_CONTENT = b"f1-rsai-fastf1-cache-v1\n"


class FastF1CacheError(RuntimeError):
    """Raised when provider cache management fails."""


@dataclass(frozen=True, slots=True)
class FastF1CacheInfo:
    """Information about a configured provider cache."""

    directory: Path
    exists: bool
    size_bytes: int
    file_count: int

    @property
    def size_megabytes(self) -> float:
        return self.size_bytes / (1024 * 1024)


@dataclass(frozen=True, slots=True)
class FastF1CacheCleanupReport:
    """Result of a controlled cache cleanup operation."""

    directory: Path
    deep: bool
    dry_run: bool
    before: FastF1CacheInfo
    after: FastF1CacheInfo
    plan: CacheCleanupPlan
    execution: CacheExecutionResult | None
    ownership_verified: bool

    @property
    def planned_removed_files(self) -> int:
        return sum(candidate.kind == CacheFileKind.STAGE_TWO for candidate in self.plan.candidates)

    @property
    def planned_reclaimed_bytes(self) -> int:
        return sum(
            candidate.size_bytes
            for candidate in self.plan.candidates
            if candidate.kind == CacheFileKind.STAGE_TWO
        )

    @property
    def http_database_planned(self) -> bool:
        return any(
            candidate.kind == CacheFileKind.HTTP_DATABASE for candidate in self.plan.candidates
        )

    @property
    def http_database_cleared(self) -> bool:
        return self.execution is not None and self.execution.http_database_cleared

    @property
    def http_records_removed(self) -> int:
        if self.execution is None:
            return 0

        return self.execution.http_records_removed

    @property
    def removed_paths(self) -> tuple[Path, ...]:
        if self.execution is None:
            return ()

        return self.execution.removed_paths

    @property
    def removed_files(self) -> int:
        return len(self.removed_paths)

    @property
    def removed_file_bytes(self) -> int:
        if self.execution is None:
            return 0

        return self.execution.removed_bytes

    @property
    def reclaimed_bytes(self) -> int:
        return max(
            0,
            self.before.size_bytes - self.after.size_bytes,
        )

    @property
    def storage_change_bytes(self) -> int:
        return self.after.size_bytes - self.before.size_bytes

    @property
    def preserved_files(self) -> tuple[Path, ...]:
        retained = set(self.plan.preserved_files)

        retained.update(
            candidate.relative_path
            for candidate in self.plan.candidates
            if candidate.kind != CacheFileKind.STAGE_TWO
        )

        return tuple(sorted(retained))


class FastF1CacheManager:
    """Manage FastF1 cache configuration and lifecycle.

    Locks coordinate cooperating F1-RSAI operations.
    They do not control unrelated external applications.

    Cache directories must be trusted local directories.
    """

    def __init__(
        self,
        config: FastF1AcquisitionConfig,
    ) -> None:
        self.config = config
        self.cache_dir = Path(config.cache_dir)

    @property
    def ownership_path(self) -> Path:
        return self.cache_dir / CACHE_OWNERSHIP_FILENAME

    @property
    def lock_path(self) -> Path:
        return self.cache_dir.parent / (f".{self.cache_dir.name}.provider.lock")

    def _create_lock(
        self,
        timeout: float | None = None,
    ) -> FileLock:
        """Create a lock outside the managed cache directory."""

        return FileLock(
            str(self.lock_path),
            timeout=(self.config.lock_timeout_seconds if timeout is None else timeout),
        )

    def _require_provider_mode(self) -> None:
        if not self.config.uses_provider:
            raise FastF1CacheError(
                "Provider cache operations are unavailable " "in snapshot-only mode."
            )

    def _validate_directory(self) -> None:
        """Validate the cache directory and its ancestors."""

        try:
            ensure_safe_ancestry(self.cache_dir)

            if self.cache_dir.exists() and not self.cache_dir.is_dir():
                raise FilesystemSafetyError("Provider cache path is not a directory.")

        except (FilesystemSafetyError, OSError) as exc:
            raise FastF1CacheError("Unsafe provider cache directory.") from exc

    def _write_ownership_marker(self) -> None:
        """Mark a newly created dedicated cache directory."""

        with self.ownership_path.open("xb") as handle:
            handle.write(CACHE_OWNERSHIP_CONTENT)

    def _verify_ownership(self) -> None:
        """Require a valid ownership marker before deletion."""

        try:
            ensure_regular_file(self.ownership_path)

            with self.ownership_path.open("rb") as handle:
                content = handle.read(len(CACHE_OWNERSHIP_CONTENT) + 1)

            if content != CACHE_OWNERSHIP_CONTENT:
                raise FastF1CacheError("Invalid provider cache ownership marker.")

        except (FilesystemSafetyError, OSError) as exc:
            raise FastF1CacheError("Cache directory ownership is not established.") from exc

    def _has_verified_ownership(self) -> bool:
        """Determine ownership without modifying the directory."""

        if not self.cache_dir.exists():
            return False

        try:
            self._verify_ownership()

        except FastF1CacheError:
            return False

        return True

    def _ensure_directory(self) -> None:
        self._validate_directory()

        if self.cache_dir.exists():
            return

        if self.config.mode == AcquisitionMode.CACHE_ONLY:
            raise FastF1CacheError("Provider cache directory does not exist.")

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self._write_ownership_marker()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize provider operations and enforce lifecycle safety."""

        with PROVIDER_HEALTH.operation_context(), self._locked_unchecked():
            PROVIDER_HEALTH.require_healthy()
            yield

    @staticmethod
    def _release_provider_thread_lock() -> None:
        """Release the thread lock and quarantine on failure."""

        try:
            _PROVIDER_LOCK.release()

        except BaseException as error:
            record_lifecycle_failure(
                error,
                LifecycleFailureKind.THREAD_LOCK_RELEASE,
                "FastF1 provider thread lock release failed.",
            )

            PROVIDER_HEALTH.record_failure(error)

            raise

    @contextmanager
    def _locked_unchecked(self) -> Iterator[None]:
        """Serialize operations with a shared timeout budget."""

        self._require_provider_mode()

        timeout = float(self.config.lock_timeout_seconds)

        if timeout > TIMEOUT_MAX:
            raise FastF1CacheError("Provider lock timeout exceeds " "the supported platform range.")

        started = monotonic()

        acquired = _PROVIDER_LOCK.acquire(
            timeout=timeout,
        )

        if not acquired:
            raise FastF1CacheError("Provider thread lock acquisition timed out.") from Timeout(
                str(self.lock_path)
            )

        with protected_cleanup(
            self._release_provider_thread_lock,
            kind=LifecycleFailureKind.THREAD_LOCK_RELEASE,
            note="FastF1 provider thread lock release failed.",
        ):
            PROVIDER_HEALTH.require_healthy()

            self._validate_directory()

            self.cache_dir.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if is_link_or_reparse_point(self.lock_path):
                raise FastF1CacheError("Unsafe provider lock path.")

            if self.lock_path.exists():
                try:
                    ensure_regular_file(self.lock_path)

                except FilesystemSafetyError as exc:
                    raise FastF1CacheError("Unsafe provider lock file.") from exc

            remaining = max(
                0.0,
                timeout - (monotonic() - started),
            )

            lock = self._create_lock(remaining)

            try:
                lock.acquire()

            except Timeout as exc:
                raise FastF1CacheError("Provider cache lock acquisition timed out.") from exc

            try:
                with protected_cleanup(
                    lock.release,
                    kind=LifecycleFailureKind.FILE_LOCK_RELEASE,
                    note="FastF1 provider file lock release failed.",
                ):
                    PROVIDER_HEALTH.require_healthy()
                    self._validate_directory()
                    yield

            except BaseException as error:
                PROVIDER_HEALTH.record_failure(error)
                raise

    def _configure_locked(self) -> None:
        """Configure the provider while holding its locks."""

        cache_path = str(self.cache_dir)

        expanded_path = os.path.expandvars(os.path.expanduser(cache_path))

        if expanded_path != cache_path:
            raise FastF1CacheError(
                "Provider cache path contains " "expandable environment variables."
            )

        self._ensure_directory()

        self._inspect_unlocked()

        if self.config.force_renew:
            self._verify_ownership()

            plan = build_cleanup_plan(
                self.cache_dir,
                self._collect_files(),
                deep=True,
            )

            execute_cleanup_plan(
                plan,
                timeout=self._sqlite_timeout(),
            )

            self._verify_ownership()

        # Never delegate destructive renewal to FastF1.
        # Renewal has already been handled by our executor.
        fastf1.Cache.configure(
            cache_dir=cache_path,
            force_renew=False,
            ignore_version=self.config.ignore_cache_version,
            use_requests_cache=self.config.use_requests_cache,
        )

        fastf1.Cache.set_enabled()

        if self.config.use_requests_cache:
            fastf1.Cache.offline_mode(self.config.mode == AcquisitionMode.CACHE_ONLY)

    def _sqlite_timeout(self) -> float:
        """Return a bounded SQLite lock timeout in seconds."""

        return min(
            float(self.config.lock_timeout_seconds),
            60.0,
        )

    @contextmanager
    def provider_context(self) -> Iterator[None]:
        """Hold provider locks throughout an acquisition."""

        state_manager = FastF1ProviderStateManager()

        with self._locked(), state_manager.provider_state_context():
            try:
                state_manager.isolate_uncached_session()
                self._configure_locked()
                state_manager.observe_sessions()

            except FastF1CacheError:
                raise

            except Exception as exc:
                raise FastF1CacheError("Unable to configure provider cache.") from exc

            yield

    def _collect_files(self) -> list[Path]:
        """Collect regular cache files without following links."""

        self._validate_directory()

        if not self.cache_dir.exists():
            return []

        files: list[Path] = []
        pending = [self.cache_dir]

        while pending:
            directory = pending.pop()

            for path in directory.iterdir():
                if is_link_or_reparse_point(path):
                    raise FastF1CacheError(f"Unsafe cache entry: {path}")

                if path.is_dir():
                    pending.append(path)

                else:
                    try:
                        ensure_regular_file(path)

                    except FilesystemSafetyError as exc:
                        raise FastF1CacheError(f"Unsafe cache file: {path}") from exc

                    if path != self.ownership_path:
                        files.append(path)

        return sorted(files)

    def _build_info(
        self,
        files: list[Path],
    ) -> FastF1CacheInfo:
        return FastF1CacheInfo(
            directory=self.cache_dir,
            exists=self.cache_dir.exists(),
            size_bytes=sum(path.stat().st_size for path in files),
            file_count=len(files),
        )

    def _inspect_unlocked(self) -> FastF1CacheInfo:
        """Inspect cache contents and calculate storage usage."""

        return self._build_info(self._collect_files())

    def inspect(self) -> FastF1CacheInfo:
        """Inspect the managed provider cache."""

        try:
            with self._locked():
                return self._inspect_unlocked()

        except FastF1CacheError:
            raise

        except OSError as exc:
            raise FastF1CacheError("Unable to inspect provider cache.") from exc

    def clear(
        self,
        *,
        deep: bool = False,
        dry_run: bool = True,
        confirm: bool = False,
    ) -> FastF1CacheCleanupReport:
        """Perform explicitly authorized cache cleanup."""

        if any(type(value) is not bool for value in (deep, dry_run, confirm)):
            raise FastF1CacheError("Cleanup options must be boolean.")

        if self.config.mode != AcquisitionMode.ONLINE:
            raise FastF1CacheError("Cache cleanup requires online mode.")

        if not dry_run and not confirm:
            raise FastF1CacheError("Destructive cache cleanup requires confirmation.")

        with self._locked():
            try:
                files = self._collect_files()

                before = self._build_info(files)

                ownership_verified = self._has_verified_ownership()

                plan = build_cleanup_plan(
                    self.cache_dir,
                    files,
                    deep=deep,
                )

                if dry_run or not before.exists:
                    return FastF1CacheCleanupReport(
                        directory=self.cache_dir,
                        deep=deep,
                        dry_run=dry_run,
                        before=before,
                        after=before,
                        plan=plan,
                        execution=None,
                        ownership_verified=ownership_verified,
                    )

                self._verify_ownership()

                execution = execute_cleanup_plan(
                    plan,
                    timeout=self._sqlite_timeout(),
                )

                self._verify_ownership()

                after = self._inspect_unlocked()

                return FastF1CacheCleanupReport(
                    directory=self.cache_dir,
                    deep=deep,
                    dry_run=False,
                    before=before,
                    after=after,
                    plan=plan,
                    execution=execution,
                    ownership_verified=True,
                )

            except FastF1CacheError:
                raise

            except Exception as exc:
                raise FastF1CacheError(
                    "Unable to clear provider cache. "
                    "Cleanup may be partially completed; "
                    "inspect and replan before retrying."
                ) from exc
