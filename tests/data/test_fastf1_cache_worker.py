from pathlib import Path
from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.fastf1 import FastF1Client
from f1_rsai.data.fastf1_cache_worker import acquire_cached_race
from f1_rsai.data.fastf1_config import AcquisitionMode
from f1_rsai.data.fastf1_network_guard import FastF1NetworkAccessError
from f1_rsai.data.ingestion.fastf1_raw import FastF1RawIngestor


@pytest.fixture
def directories(tmp_path):
    cache = tmp_path / "cache"
    output = tmp_path / "output"

    cache.mkdir()

    return cache, output


@pytest.fixture
def acquisition(monkeypatch):
    mocked = Mock()

    monkeypatch.setattr(
        FastF1Client,
        "_acquire_once",
        mocked,
    )

    return mocked


@pytest.fixture
def persistence(monkeypatch):
    mocked = Mock(return_value=Path("validated_snapshot"))

    monkeypatch.setattr(
        FastF1RawIngestor,
        "save",
        mocked,
    )

    return mocked


def test_successful_worker(
    directories,
    acquisition,
    persistence,
):
    cache, output = directories

    result = acquire_cached_race(
        2024,
        4,
        cache,
        output,
    )

    assert result == persistence.return_value

    acquisition.assert_called_once()

    persistence.assert_called_once_with(acquisition.return_value)


def test_request_identity(
    directories,
    acquisition,
    persistence,
):
    cache, output = directories

    acquire_cached_race(
        2024,
        4,
        cache,
        output,
    )

    request = acquisition.call_args.args[0]

    assert request.season == 2024
    assert request.round == 4


def test_cache_only_configuration(
    directories,
    monkeypatch,
    persistence,
):
    cache, output = directories

    def acquire(client, request):
        assert client.config.mode is AcquisitionMode.CACHE_ONLY
        assert not client.config.permits_network
        assert not client.config.permits_authentication
        assert not client.config.force_renew
        assert client.config.use_requests_cache

        assert request.season == 2024
        assert request.round == 4

        return Mock()

    monkeypatch.setattr(
        FastF1Client,
        "_acquire_once",
        acquire,
    )

    acquire_cached_race(
        2024,
        4,
        cache,
        output,
    )

    persistence.assert_called_once()


def test_missing_cache_fails_closed(
    tmp_path,
    acquisition,
    persistence,
):
    cache = tmp_path / "missing_cache"
    output = tmp_path / "output"

    with pytest.raises(FileNotFoundError):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )

    acquisition.assert_not_called()
    persistence.assert_not_called()

    assert not cache.exists()
    assert not output.exists()


@pytest.mark.parametrize(
    "season,round_number",
    [
        (2017, 4),
        (2024, 0),
        (2024, -1),
        (True, 4),
    ],
)
def test_invalid_request_rejected(
    directories,
    acquisition,
    persistence,
    season,
    round_number,
):
    cache, output = directories

    with pytest.raises(ValueError):
        acquire_cached_race(
            season,
            round_number,
            cache,
            output,
        )

    acquisition.assert_not_called()
    persistence.assert_not_called()


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_acquisition_failure_prevents_persistence(
    directories,
    acquisition,
    persistence,
    error_type,
):
    cache, output = directories

    acquisition.side_effect = error_type("Acquisition failed")

    with pytest.raises(error_type):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )

    acquisition.assert_called_once()
    persistence.assert_not_called()


def test_network_access_blocked(
    directories,
    acquisition,
    persistence,
):
    import socket

    cache, output = directories

    def attempt_network(*args):
        socket.getaddrinfo(
            "localhost",
            80,
        )

    acquisition.side_effect = attempt_network

    with pytest.raises(FastF1NetworkAccessError):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )

    persistence.assert_not_called()


def test_suppressed_network_violation_blocks_persistence(
    directories,
    acquisition,
    persistence,
):
    import socket

    cache, output = directories

    def attempt_network(*args):
        try:
            socket.getaddrinfo(
                "localhost",
                80,
            )

        except FastF1NetworkAccessError:
            return Mock()

        pytest.fail("Network operation was not blocked.")

    acquisition.side_effect = attempt_network

    with pytest.raises(
        RuntimeError,
        match="attempted network access",
    ):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )

    persistence.assert_not_called()


def test_authentication_blocked(
    directories,
    acquisition,
    persistence,
):
    import fastf1

    cache, output = directories

    def authenticate(*args):
        fastf1.set_auth_method(None)

    acquisition.side_effect = authenticate

    with pytest.raises(
        RuntimeError,
        match="Authentication is prohibited",
    ):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )

    persistence.assert_not_called()


def test_suppressed_authentication_attempt_rejected(
    directories,
    acquisition,
    persistence,
):
    import fastf1

    cache, output = directories

    def authenticate(*args):
        try:
            fastf1.set_auth_method(None)

        except RuntimeError:
            return Mock()

        pytest.fail("Authentication was not blocked.")

    acquisition.side_effect = authenticate

    with pytest.raises(
        RuntimeError,
        match="attempted authentication",
    ):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )

    persistence.assert_not_called()


def test_persistence_failure_propagates(
    directories,
    acquisition,
    persistence,
):
    cache, output = directories

    persistence.side_effect = RuntimeError("Persistence failed")

    with pytest.raises(
        RuntimeError,
        match="Persistence failed",
    ):
        acquire_cached_race(
            2024,
            4,
            cache,
            output,
        )


def test_network_functions_restored(
    directories,
    acquisition,
    persistence,
):
    import socket

    cache, output = directories

    original = socket.getaddrinfo

    acquire_cached_race(
        2024,
        4,
        cache,
        output,
    )

    assert socket.getaddrinfo is original


def test_authentication_function_restored(
    directories,
    acquisition,
    persistence,
):
    import fastf1

    cache, output = directories

    original = fastf1.set_auth_method

    acquire_cached_race(
        2024,
        4,
        cache,
        output,
    )

    assert fastf1.set_auth_method is original
