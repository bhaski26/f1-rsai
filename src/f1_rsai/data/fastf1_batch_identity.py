from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from f1_rsai.data.fastf1_batch_contract import (
    FastF1BatchConfig,
    FastF1BatchRequest,
)

BATCH_IDENTITY_VERSION = 1


class FastF1BatchIdentityError(ValueError):
    """Raised when batch identity cannot be established."""


def canonical_json(payload: object) -> str:
    """Serialize a payload deterministically."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def batch_identity_payload(
    request: FastF1BatchRequest,
    config: FastF1BatchConfig,
) -> dict[str, object]:
    """Build a configuration-aware batch identity."""

    if not isinstance(request, FastF1BatchRequest):
        raise FastF1BatchIdentityError("Invalid batch request.")

    if not isinstance(config, FastF1BatchConfig):
        raise FastF1BatchIdentityError("Invalid batch configuration.")

    acquisition = config.acquisition
    selection = config.snapshot_selection

    selection_payload = None

    if selection is not None:
        selection_payload = {
            "mode": selection.mode.value,
            "timestamp": (
                selection.timestamp.isoformat() if selection.timestamp is not None else None
            ),
        }

    retry = asdict(acquisition.retry)

    for key in (
        "initial_delay_seconds",
        "backoff_multiplier",
        "maximum_delay_seconds",
    ):
        retry[key] = float(retry[key])

    return {
        "identity_version": BATCH_IDENTITY_VERSION,
        "provider": "fastf1",
        "races": [
            {
                "season": race.season,
                "round": race.round,
            }
            for race in request.races
        ],
        "acquisition": {
            "mode": acquisition.mode.value,
            "authentication_method": (acquisition.authentication_method.value),
            "cache_dir": str(Path(acquisition.cache_dir)),
            "raw_dir": str(Path(acquisition.raw_dir)),
            "force_renew": acquisition.force_renew,
            "ignore_cache_version": (acquisition.ignore_cache_version),
            "use_requests_cache": (acquisition.use_requests_cache),
            "lock_timeout_seconds": float(acquisition.lock_timeout_seconds),
            "retry": retry,
        },
        "execution": {
            "existing_snapshot_policy": (config.existing_snapshot_policy.value),
            "failure_policy": (config.failure_policy.value),
            "minimum_interval_seconds": float(config.minimum_interval_seconds),
            "rate_limit_cooldown_seconds": float(config.rate_limit_cooldown_seconds),
            "snapshot_selection": selection_payload,
        },
    }


def batch_execution_fingerprint(
    request: FastF1BatchRequest,
    config: FastF1BatchConfig,
) -> str:
    """Calculate the persistent execution identity."""

    payload = batch_identity_payload(
        request,
        config,
    )

    encoded = canonical_json(payload).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()
