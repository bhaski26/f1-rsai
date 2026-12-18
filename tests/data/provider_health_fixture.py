import pytest

from f1_rsai.data import fastf1_cache
from f1_rsai.data.fastf1_lifecycle import ProviderHealthGuard


@pytest.fixture(autouse=True)
def isolated_provider_health(monkeypatch):
    """Give each test an independent provider health state."""

    monkeypatch.setattr(
        fastf1_cache,
        "PROVIDER_HEALTH",
        ProviderHealthGuard(),
    )
