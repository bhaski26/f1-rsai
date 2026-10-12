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
            raise TypeError("Jolpica API response must be a JSON object.")

        return data

    def get_pages(
        self,
        endpoint: str,
        page_size: int = 100,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all raw API pages from a paginated Jolpica endpoint."""

        if page_size <= 0:
            raise ValueError("page_size must be greater than zero.")

        base_params = dict(params or {})
        pages: list[dict[str, Any]] = []
        offset = 0

        while True:
            request_params = {
                **base_params,
                "limit": page_size,
                "offset": offset,
            }

            page = self.get(endpoint, request_params)
            pages.append(page)

            mrdata = page.get("MRData", {})
            total = int(mrdata.get("total", "0"))

            offset += page_size

            if offset >= total:
                break

        return pages
