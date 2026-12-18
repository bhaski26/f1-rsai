from __future__ import annotations

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_cache_subprocess import (
    FastF1CacheSubprocess,
)
from f1_rsai.data.fastf1_config import (
    FastF1AcquisitionConfig,
)


def acquire_cached_session(
    request: FastF1SessionRequest,
    config: FastF1AcquisitionConfig,
) -> FastF1SessionData:
    """Acquire historical data through an isolated cache-only worker."""

    manager = FastF1CacheSubprocess(config)

    return manager.fetch_race(request)
