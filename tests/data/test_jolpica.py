from unittest.mock import Mock

import pytest

from f1_rsai.data.clients.jolpica import JolpicaClient


def test_jolpica_client_builds_correct_url() -> None:
    client = JolpicaClient()

    mock_response = Mock()
    mock_response.json.return_value = {"MRData": {}}
    mock_response.raise_for_status.return_value = None

    client.session.get = Mock(return_value=mock_response)

    client.get("2024/4/results")

    client.session.get.assert_called_once_with(
        "https://api.jolpi.ca/ergast/f1/2024/4/results",
        params=None,
        timeout=30.0,
    )


def test_jolpica_client_returns_json() -> None:
    client = JolpicaClient()

    expected = {"MRData": {"RaceTable": {}}}

    mock_response = Mock()
    mock_response.json.return_value = expected
    mock_response.raise_for_status.return_value = None

    client.session.get = Mock(return_value=mock_response)

    result = client.get("2024/4/results")

    assert result == expected


def test_jolpica_client_raises_for_http_error() -> None:
    client = JolpicaClient()

    mock_response = Mock()
    mock_response.raise_for_status.side_effect = Exception("HTTP error")

    client.session.get = Mock(return_value=mock_response)

    with pytest.raises(Exception, match="HTTP error"):
        client.get("2024/4/results")


def test_jolpica_client_rejects_non_object_json() -> None:
    client = JolpicaClient()

    mock_response = Mock()
    mock_response.json.return_value = ["invalid", "response"]
    mock_response.raise_for_status.return_value = None

    client.session.get = Mock(return_value=mock_response)

    with pytest.raises(
        TypeError,
        match="Jolpica API response must be a JSON object",
    ):
        client.get("2024/4/results")


def test_get_passes_limit_and_offset(monkeypatch):
    """get() should pass pagination parameters to the API."""
    client = JolpicaClient()

    captured = {}

    def mock_get(url, params=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout

        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"MRData": {"total": "905"}}

        return MockResponse()

    monkeypatch.setattr(client.session, "get", mock_get)

    client.get(
        "2024/4/laps",
        params={"limit": 5, "offset": 30},
    )

    assert captured["params"] == {
        "limit": 5,
        "offset": 30,
    }


def test_get_preserves_custom_params(monkeypatch):
    """get() should preserve endpoint-specific parameters."""
    client = JolpicaClient()

    captured = {}

    def mock_get(url, params=None, timeout=None):
        captured["params"] = params

        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"MRData": {"total": "1"}}

        return MockResponse()

    monkeypatch.setattr(client.session, "get", mock_get)

    client.get(
        "2024/4/results",
        params={
            "limit": 10,
            "offset": 20,
            "some_future_parameter": "value",
        },
    )

    assert captured["params"] == {
        "limit": 10,
        "offset": 20,
        "some_future_parameter": "value",
    }


def test_get_pages_fetches_all_pages(monkeypatch):
    """get_pages() should continue until all records are fetched."""
    client = JolpicaClient()

    calls = []

    responses = [
        {
            "MRData": {
                "limit": "5",
                "offset": "0",
                "total": "12",
            }
        },
        {
            "MRData": {
                "limit": "5",
                "offset": "5",
                "total": "12",
            }
        },
        {
            "MRData": {
                "limit": "5",
                "offset": "10",
                "total": "12",
            }
        },
    ]

    def mock_get(url, params=None, timeout=None):
        calls.append(params)

        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return responses[len(calls) - 1]

        return MockResponse()

    monkeypatch.setattr(client.session, "get", mock_get)

    pages = client.get_pages(
        "2024/4/laps",
        page_size=5,
    )

    assert len(pages) == 3

    assert calls == [
        {"limit": 5, "offset": 0},
        {"limit": 5, "offset": 5},
        {"limit": 5, "offset": 10},
    ]


def test_get_pages_preserves_custom_params(monkeypatch):
    """get_pages() should preserve parameters other than pagination."""
    client = JolpicaClient()

    calls = []

    def mock_get(url, params=None, timeout=None):
        calls.append(params)

        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "MRData": {
                        "limit": "5",
                        "offset": str(params["offset"]),
                        "total": "5",
                    }
                }

        return MockResponse()

    monkeypatch.setattr(client.session, "get", mock_get)

    client.get_pages(
        "2024/4/laps",
        page_size=5,
        params={"foo": "bar"},
    )

    assert calls == [
        {
            "foo": "bar",
            "limit": 5,
            "offset": 0,
        }
    ]


def test_get_pages_rejects_invalid_page_size():
    """get_pages() should reject non-positive page sizes."""
    client = JolpicaClient()

    try:
        client.get_pages("2024/4/laps", page_size=0)
    except ValueError as exc:
        assert str(exc) == "page_size must be greater than zero."
    else:
        raise AssertionError("Expected ValueError")
