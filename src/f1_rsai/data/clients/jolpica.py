from __future__ import annotations

from typing import Any

import requests


class JolpicaClient:
    """Client for the Jolpica-F1 historical data API."""

    BASE_URL = "https://api.jolpi.ca/ergast/f1"

    def __init__(
        self,
        timeout: float = 30.0,
        user_agent: str = "f1-rsai/0.1.0",
    ) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    def get(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fetch a JSON response from a Jolpica endpoint."""

        url = f"{self.BASE_URL}/{endpoint.lstrip('/')}"

        response = self.session.get(
            url,
            params=params,
            timeout=self.timeout,
        )

        response.raise_for_status()

        data: Any = response.json()

        if not isinstance(data, dict):
            raise ValueError("Jolpica API response must be a JSON object.")

        return data