"""Phase 11 security, monitoring and reproducibility acceptance tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_race_dashboard_library_refresh import (
    make_dataset,
)

from f1_rsai.dashboard.dashboard_operations import (
    build_reproducibility_manifest,
)
from f1_rsai.dashboard.dashboard_security import (
    ConnectionGate,
    local_request_allowed,
    read_static_asset,
    safe_asset_components,
    validate_static_directory,
)
from f1_rsai.dashboard.dashboard_server import (
    DashboardRequestHandler,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)

MIME_TYPES = {
    ".html": "text/html",
    ".js": "application/javascript",
    ".css": "text/css",
    ".json": "application/json",
}

ROUTES = frozenset(
    {
        "/",
        "/historical",
    }
)


def make_headers(
    fields: list[tuple[str, str]],
) -> Message:
    headers = Message()

    for name, value in fields:
        headers[name] = value

    return headers


def test_connection_capacity() -> None:
    gate = ConnectionGate(capacity=2)

    assert gate.try_acquire()
    assert gate.try_acquire()
    assert not gate.try_acquire()

    stats = gate.statistics()

    assert stats.active == 2
    assert stats.peak_active == 2
    assert stats.accepted == 2
    assert stats.rejected == 1

    gate.release()

    assert gate.try_acquire()

    gate.release()
    gate.release()

    assert gate.statistics().active == 0


def test_concurrent_admission_is_bounded() -> None:
    gate = ConnectionGate(capacity=3)

    def attempt(
        _: int,
    ) -> bool:
        return gate.try_acquire()

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(
            executor.map(
                attempt,
                range(24),
            )
        )

    assert sum(results) == 3

    stats = gate.statistics()

    assert stats.active == 3
    assert stats.accepted == 3
    assert stats.rejected == 21
    assert stats.peak_active == 3

    for _ in range(3):
        gate.release()

    assert gate.statistics().active == 0


@pytest.mark.parametrize(
    "capacity",
    [
        0,
        -1,
        True,
    ],
)
def test_invalid_connection_capacity(
    capacity: int,
) -> None:
    with pytest.raises(ValueError):
        ConnectionGate(capacity)


def test_unbalanced_release_is_rejected() -> None:
    gate = ConnectionGate(capacity=1)

    with pytest.raises(RuntimeError):
        gate.release()


@pytest.mark.parametrize(
    "fields",
    [
        [
            ("Host", "127.0.0.1:8765"),
        ],
        [
            ("Host", "localhost:8765"),
            ("Origin", "http://localhost:8765"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Sec-Fetch-Site", "same-origin"),
            ("Content-Length", "0"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Sec-Fetch-Site", "none"),
        ],
    ],
)
def test_valid_local_requests(
    fields: list[tuple[str, str]],
) -> None:
    assert local_request_allowed(
        make_headers(fields),
        8765,
    )


@pytest.mark.parametrize(
    "fields",
    [
        [],
        [
            ("Host", "example.invalid"),
        ],
        [
            ("Host", "127.0.0.1:9000"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Host", "127.0.0.1:8765"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Host", "example.invalid"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Origin", "null"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Origin", "http://127.0.0.1:8765"),
            ("Origin", "http://127.0.0.1:8765"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Origin", "https://example.invalid"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Sec-Fetch-Site", "cross-site"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Sec-Fetch-Site", "same-site"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Content-Length", "10"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Content-Length", "0"),
            ("Content-Length", "0"),
        ],
        [
            ("Host", "127.0.0.1:8765"),
            ("Transfer-Encoding", "chunked"),
        ],
    ],
)
def test_ambiguous_or_unsafe_requests(
    fields: list[tuple[str, str]],
) -> None:
    assert not local_request_allowed(
        make_headers(fields),
        8765,
    )


def test_server_uses_strict_origin_policy() -> None:
    handler = Mock(spec=DashboardRequestHandler)

    handler.headers = make_headers(
        [
            ("Host", "127.0.0.1:8765"),
            ("Host", "127.0.0.1:8765"),
        ]
    )

    server = Mock()

    server.server_port = 8765

    assert not DashboardRequestHandler._allowed_origin(
        handler,
        server,
    )


@pytest.mark.parametrize(
    "path",
    [
        "//assets/app.js",
        "/../secret.json",
        "/assets/../secret.json",
        "/assets/%2e%2e/secret.json",
        "/.env",
        "/assets/.hidden.js",
        "/assets//app.js",
        "/assets/app.js:secret",
        "/assets/CON.js",
        "/assets/NUL.js",
        "/assets/app.js.",
        "/assets\\\\app.js",
        "/assets/app.js\\x00",
        "assets/app.js",
    ],
)
def test_unsafe_asset_components(
    path: str,
) -> None:
    assert safe_asset_components(path) is None


def make_frontend(
    root: Path,
) -> Path:
    root.mkdir(parents=True)

    (root / "assets").mkdir()

    (root / "index.html").write_text(
        "<html><body>F1-RSAI</body></html>",
        encoding="utf-8",
    )

    (root / "assets" / "app.js").write_text(
        "console.log('studio');",
        encoding="utf-8",
    )

    return root


def test_static_frontend_serving(
    tmp_path: Path,
) -> None:
    root = make_frontend(tmp_path / "dist")

    assert validate_static_directory(root) == root

    page = read_static_asset(
        root,
        "/historical",
        ROUTES,
        MIME_TYPES,
    )

    assert page is not None

    assert page[0] == "text/html"

    assert b"F1-RSAI" in page[1]

    asset = read_static_asset(
        root,
        "/assets/app.js",
        ROUTES,
        MIME_TYPES,
    )

    assert asset is not None

    assert asset[0] == ("application/javascript")

    assert b"studio" in asset[1]


def test_static_asset_budget(
    tmp_path: Path,
) -> None:
    root = make_frontend(tmp_path / "dist")

    assert (
        read_static_asset(
            root,
            "/assets/app.js",
            ROUTES,
            MIME_TYPES,
            max_bytes=4,
        )
        is None
    )


def test_disallowed_static_extension(
    tmp_path: Path,
) -> None:
    root = make_frontend(tmp_path / "dist")

    (root / "private.txt").write_text(
        "private evidence",
        encoding="utf-8",
    )

    assert (
        read_static_asset(
            root,
            "/private.txt",
            ROUTES,
            MIME_TYPES,
        )
        is None
    )


def test_static_link_is_rejected(
    tmp_path: Path,
) -> None:
    root = make_frontend(tmp_path / "dist")

    external = tmp_path / "outside.js"

    external.write_text(
        "outside",
        encoding="utf-8",
    )

    linked = root / "assets" / "linked.js"

    try:
        linked.hardlink_to(external)

    except (OSError, NotImplementedError):
        pytest.skip("Hard-link creation unavailable.")

    assert (
        read_static_asset(
            root,
            "/assets/linked.js",
            ROUTES,
            MIME_TYPES,
        )
        is None
    )


def test_reproducibility_manifest_is_deterministic(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"

    source = root / "frontend" / "src"

    source.mkdir(parents=True)

    app = source / "App.tsx"

    app.write_text(
        "export const app = 'studio';",
        encoding="utf-8",
    )

    make_frontend(root / "frontend" / "dist")

    directory = root / "canonical"

    store = CanonicalRaceStore(directory)

    path = store.save(make_dataset())

    first = build_reproducibility_manifest(
        root,
        directory,
    )

    second = build_reproducibility_manifest(
        root,
        directory,
    )

    assert first == second

    assert first["deployment_authorized"] is False

    assert first["network_contacted"] is False

    assert first["authentication_attempted"] is False

    assert first["historical_archive"]["race_count"] == 1

    assert first["historical_archive"]["races"][0]["digest"] == path.stem

    assert first["historical_archive"]["races"][0]["source"] == "test_fixture"

    assert len(first["reproducibility_fingerprint"]) == 64

    app.write_text(
        "export const app = 'updated';",
        encoding="utf-8",
    )

    third = build_reproducibility_manifest(
        root,
        directory,
    )

    assert third["reproducibility_fingerprint"] != first["reproducibility_fingerprint"]

    assert third["historical_archive"] == first["historical_archive"]
