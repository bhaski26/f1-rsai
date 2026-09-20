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
        ValueError,
        match="Jolpica API response must be a JSON object",
    ):
        client.get("2024/4/results")