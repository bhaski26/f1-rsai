"""Local dashboard transport and static resource safety policies."""

from __future__ import annotations

import re
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from email.message import Message
from pathlib import Path, PureWindowsPath
from threading import Lock

from f1_rsai.dashboard.dashboard_contract import DashboardError
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

MAX_HTTP_CONNECTIONS = 16

MAX_STATIC_ASSET_BYTES = 32 * 1024 * 1024

MAX_HTTP_RESPONSE_BYTES = 64 * 1024 * 1024

ASSET_COMPONENT = re.compile(r"[A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class ConnectionStatistics:
    """Process-local connection capacity snapshot."""

    capacity: int
    active: int
    accepted: int
    rejected: int
    peak_active: int


class ConnectionGate:
    """Bound the number of concurrent HTTP connection workers."""

    def __init__(
        self,
        capacity: int = MAX_HTTP_CONNECTIONS,
    ) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Connection capacity must " "be a positive integer.")

        self._capacity = capacity

        self._active = 0
        self._accepted = 0
        self._rejected = 0
        self._peak_active = 0

        self._lock = Lock()

    def try_acquire(self) -> bool:
        """Acquire a connection slot without blocking."""

        with self._lock:
            if self._active >= self._capacity:
                self._rejected += 1

                return False

            self._active += 1
            self._accepted += 1

            self._peak_active = max(
                self._peak_active,
                self._active,
            )

            return True

    def release(self) -> None:
        """Release a previously acquired slot."""

        with self._lock:
            if self._active < 1:
                raise RuntimeError("Connection capacity released " "without acquisition.")

            self._active -= 1

    def statistics(
        self,
    ) -> ConnectionStatistics:
        with self._lock:
            return ConnectionStatistics(
                capacity=self._capacity,
                active=self._active,
                accepted=self._accepted,
                rejected=self._rejected,
                peak_active=self._peak_active,
            )


def local_request_allowed(
    headers: Message,
    port: int,
) -> bool:
    """Validate local request authority and unambiguous framing.

    This is a local transport policy, not user authentication.
    """

    hosts = headers.get_all("Host") or []

    origins = headers.get_all("Origin") or []

    fetch_sites = headers.get_all("Sec-Fetch-Site") or []

    content_lengths = headers.get_all("Content-Length") or []

    transfer_encodings = headers.get_all("Transfer-Encoding") or []

    allowed_hosts = {
        f"127.0.0.1:{port}",
        f"localhost:{port}",
    }

    if len(hosts) != 1 or hosts[0] not in allowed_hosts:
        return False

    if len(origins) > 1:
        return False

    if origins and origins[0] != f"http://{hosts[0]}":
        return False

    if len(fetch_sites) > 1:
        return False

    if fetch_sites and fetch_sites[0] not in {
        "same-origin",
        "none",
    }:
        return False

    # Read-only GET requests must not carry ambiguous body framing.
    if transfer_encodings:
        return False

    return content_lengths in (
        [],
        ["0"],
    )


def validate_static_directory(
    directory: Path | None,
) -> Path | None:
    """Validate an optional compiled frontend directory."""

    if directory is None:
        return None

    try:
        normalized = normalize_directory_path(directory)

        index = normalized / "index.html"

        ensure_safe_ancestry(index)

        ensure_regular_file(index)

        if index.stat().st_size > MAX_STATIC_ASSET_BYTES:
            raise ValueError("Frontend index exceeds resource budget.")

        return normalized

    except (OSError, ValueError) as error:
        raise DashboardError("Static frontend directory must " "contain index.html.") from error


def safe_asset_components(
    request_path: str,
) -> tuple[str, ...] | None:
    """Validate literal frontend path components."""

    if not request_path.startswith("/") or request_path.startswith("//"):
        return None

    components = tuple(request_path[1:].split("/"))

    if not components:
        return None

    for component in components:
        if (
            not component
            or component.startswith(".")
            or component.endswith(".")
            or ASSET_COMPONENT.fullmatch(component) is None
            or PureWindowsPath(component).is_reserved()
        ):
            return None

    return components


def read_static_asset(
    directory: Path,
    request_path: str,
    spa_routes: AbstractSet[str],
    mime_types: Mapping[str, str],
    *,
    max_bytes: int = MAX_STATIC_ASSET_BYTES,
) -> tuple[str, bytes] | None:
    """Read an allowlisted static asset within a bounded budget."""

    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("Static asset budget must " "be a positive integer.")

    if request_path in spa_routes:
        components: tuple[str, ...] = ("index.html",)

    else:
        validated = safe_asset_components(request_path)

        if validated is None:
            return None

        components = validated

    try:
        root = normalize_directory_path(directory)

        target = root.joinpath(*components)

        ensure_safe_ancestry(target)

        ensure_regular_file(target)

        if not target.is_relative_to(root):
            return None

        mime_type = mime_types.get(target.suffix.lower())

        if mime_type is None:
            return None

        before = target.lstat()

        if before.st_size > max_bytes:
            return None

        with target.open("rb") as stream:
            content = stream.read(max_bytes + 1)

        if len(content) > max_bytes:
            return None

        ensure_safe_ancestry(target)

        ensure_regular_file(target)

        after = target.lstat()

        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
            or before.st_ino != after.st_ino
            or before.st_dev != after.st_dev
        ):
            return None

        if len(content) != after.st_size:
            return None

        return mime_type, content

    except (OSError, ValueError):
        return None
