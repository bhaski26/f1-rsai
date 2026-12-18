from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import fastf1
import pytest

from f1_rsai.data.fastf1_cache import FastF1CacheManager
from f1_rsai.data.fastf1_cache_cleanup import HTTP_CACHE_FILENAME
from f1_rsai.data.fastf1_config import FastF1AcquisitionConfig
from f1_rsai.data.fastf1_provider_state import ProviderStateSnapshot

RESPONSE_BODY = b'{"source":"local-test-server","valid":true}'

REQUEST_TIMEOUT = 5.0


class LocalRequestHandler(BaseHTTPRequestHandler):
    """Serve deterministic HTTP responses for cache verification."""

    request_count = 0

    def do_GET(self):
        type(self).request_count += 1

        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/data")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if self.path != "/data":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "application/json",
        )
        self.send_header(
            "Content-Length",
            str(len(RESPONSE_BODY)),
        )
        self.send_header(
            "Cache-Control",
            "public, max-age=3600",
        )
        self.end_headers()

        self.wfile.write(RESPONSE_BODY)

    def log_message(self, format, *args):
        """Suppress test-server request logging."""


@pytest.fixture
def local_server() -> Iterator:
    class Handler(LocalRequestHandler):
        request_count = 0

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        Handler,
    )

    thread = Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )

    thread.start()

    host, port = server.server_address

    try:
        yield f"http://{host}:{port}", Handler

    finally:
        server.shutdown()
        server.server_close()

        thread.join(timeout=5.0)

        assert not thread.is_alive()


@pytest.fixture
def manager(tmp_path):
    return FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=tmp_path / "cache",
            raw_dir=tmp_path / "raw",
        )
    )


def fetch(url):
    response = fastf1.Cache.requests_get(
        url,
        timeout=REQUEST_TIMEOUT,
        proxies={"http": "", "https": ""},
    )

    assert response.status_code == 200

    return response


def test_real_http_response_is_cached(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        first = fetch(f"{base_url}/data")

        assert first.content == RESPONSE_BODY
        assert not first.from_cache
        assert handler.request_count == 1

        second = fetch(f"{base_url}/data")

        assert second.content == RESPONSE_BODY
        assert second.from_cache
        assert handler.request_count == 1


def test_cached_response_survives_provider_reconfiguration(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        first = fetch(f"{base_url}/data")

        assert not first.from_cache

    with manager.provider_context():
        second = fetch(f"{base_url}/data")

        assert second.from_cache
        assert second.content == first.content

    assert handler.request_count == 1


def test_cached_response_preserves_json(
    manager,
    local_server,
):
    base_url, _ = local_server

    with manager.provider_context():
        original = fetch(f"{base_url}/data")

    with manager.provider_context():
        cached = fetch(f"{base_url}/data")

        assert cached.from_cache

        assert cached.json() == original.json()

        assert cached.json() == {
            "source": "local-test-server",
            "valid": True,
        }


def test_cached_response_preserves_headers(
    manager,
    local_server,
):
    base_url, _ = local_server

    with manager.provider_context():
        original = fetch(f"{base_url}/data")

    with manager.provider_context():
        cached = fetch(f"{base_url}/data")

        assert cached.from_cache

        assert cached.headers["Content-Type"] == original.headers["Content-Type"]

        assert cached.headers["Cache-Control"] == original.headers["Cache-Control"]


def test_http_cache_database_created(
    manager,
    local_server,
):
    base_url, _ = local_server

    with manager.provider_context():
        fetch(f"{base_url}/data")

    database = manager.cache_dir / HTTP_CACHE_FILENAME

    assert database.is_file()
    assert database.stat().st_size > 0


def test_shallow_cleanup_preserves_cached_response(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        fetch(f"{base_url}/data")

    report = manager.clear(
        deep=False,
        dry_run=False,
        confirm=True,
    )

    assert not report.http_database_cleared

    with manager.provider_context():
        cached = fetch(f"{base_url}/data")

        assert cached.from_cache
        assert cached.content == RESPONSE_BODY

    assert handler.request_count == 1


def test_deep_dry_run_preserves_cached_response(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        fetch(f"{base_url}/data")

    report = manager.clear(
        deep=True,
        dry_run=True,
    )

    assert report.http_database_planned
    assert not report.http_database_cleared

    with manager.provider_context():
        cached = fetch(f"{base_url}/data")

        assert cached.from_cache

    assert handler.request_count == 1


def test_deep_cleanup_removes_serialized_response(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        fetch(f"{base_url}/data")

    report = manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    assert report.http_database_cleared
    assert report.http_records_removed >= 1

    with manager.provider_context():
        response = fetch(f"{base_url}/data")

        assert not response.from_cache
        assert response.content == RESPONSE_BODY

    assert handler.request_count == 2


def test_cache_refills_after_deep_cleanup(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        fetch(f"{base_url}/data")

    manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    with manager.provider_context():
        first = fetch(f"{base_url}/data")
        second = fetch(f"{base_url}/data")

        assert not first.from_cache
        assert second.from_cache

        assert first.content == second.content

    assert handler.request_count == 2


def test_redirect_response_is_cached(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        first = fetch(f"{base_url}/redirect")

        assert not first.from_cache
        assert first.content == RESPONSE_BODY
        assert handler.request_count == 2

        second = fetch(f"{base_url}/redirect")

        assert second.from_cache
        assert second.content == RESPONSE_BODY

    assert handler.request_count == 2


def test_deep_cleanup_removes_redirect_cache(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        fetch(f"{base_url}/redirect")

    report = manager.clear(
        deep=True,
        dry_run=False,
        confirm=True,
    )

    assert report.http_database_cleared
    assert report.http_records_removed >= 2

    with manager.provider_context():
        response = fetch(f"{base_url}/redirect")

        assert not response.from_cache
        assert response.content == RESPONSE_BODY

    assert handler.request_count == 4


def test_force_renew_refetches_http_response(
    manager,
    local_server,
):
    base_url, handler = local_server

    with manager.provider_context():
        fetch(f"{base_url}/data")

    renewal = FastF1CacheManager(
        FastF1AcquisitionConfig(
            cache_dir=manager.cache_dir,
            raw_dir=manager.config.raw_dir,
            force_renew=True,
        )
    )

    with renewal.provider_context():
        response = fetch(f"{base_url}/data")

        assert not response.from_cache

    assert handler.request_count == 2


def test_real_http_backend_connections_closed(
    manager,
    local_server,
):
    base_url, _ = local_server

    with manager.provider_context():
        fetch(f"{base_url}/data")

        session = fastf1.Cache._requests_session_cached

    assert session.cache.responses._connection is None
    assert session.cache.redirects._connection is None


def test_provider_state_restored_after_http_request(
    manager,
    local_server,
):
    base_url, _ = local_server

    snapshot = ProviderStateSnapshot.capture()

    with manager.provider_context():
        fetch(f"{base_url}/data")

    for name, value in snapshot.attributes:
        assert getattr(fastf1.Cache, name) is value


def test_cached_response_survives_acquisition_failure(
    manager,
    local_server,
):
    base_url, handler = local_server

    with (
        pytest.raises(
            RuntimeError,
            match="Acquisition failed",
        ),
        manager.provider_context(),
    ):
        fetch(f"{base_url}/data")

        raise RuntimeError("Acquisition failed")

    with manager.provider_context():
        cached = fetch(f"{base_url}/data")

        assert cached.from_cache
        assert cached.content == RESPONSE_BODY

    assert handler.request_count == 1
