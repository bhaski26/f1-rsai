from dataclasses import replace
from datetime import UTC, datetime

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_identity import (
    FastF1BatchIdentityError,
    batch_execution_fingerprint,
    batch_identity_payload,
    canonical_json,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
    FastF1RetryConfig,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    SnapshotSelection,
    SnapshotSelectionMode,
)


def make_request():
    return FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 4),
        )
    )


def make_config(tmp_path):
    return FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            raw_dir=tmp_path / "raw",
            cache_dir=tmp_path / "cache",
        )
    )


def test_identity_is_deterministic(tmp_path):
    request = make_request()
    config = make_config(tmp_path)

    assert batch_execution_fingerprint(request, config) == batch_execution_fingerprint(
        request, config
    )


def test_identity_length(tmp_path):
    assert (
        len(
            batch_execution_fingerprint(
                make_request(),
                make_config(tmp_path),
            )
        )
        == 64
    )


def test_request_order_does_not_change_identity(
    tmp_path,
):
    request = make_request()
    config = make_config(tmp_path)

    reversed_request = FastF1BatchRequest(races=tuple(reversed(request.races)))

    assert batch_execution_fingerprint(request, config) == batch_execution_fingerprint(
        reversed_request, config
    )


def test_different_races_change_identity(tmp_path):
    config = make_config(tmp_path)

    other = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    assert batch_execution_fingerprint(make_request(), config) != batch_execution_fingerprint(
        other, config
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"existing_snapshot_policy": ExistingSnapshotPolicy.REFRESH},
        {"failure_policy": BatchFailurePolicy.STOP},
        {"minimum_interval_seconds": 5},
        {"rate_limit_cooldown_seconds": 120},
    ],
)
def test_execution_policy_changes_identity(
    tmp_path,
    changes,
):
    request = make_request()
    config = make_config(tmp_path)

    changed = replace(config, **changes)

    assert batch_execution_fingerprint(request, config) != batch_execution_fingerprint(
        request, changed
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": AcquisitionMode.CACHE_ONLY},
        {"mode": AcquisitionMode.SNAPSHOT_ONLY},
        {"ignore_cache_version": True},
        {"use_requests_cache": False},
        {"lock_timeout_seconds": 120},
        {"retry": FastF1RetryConfig(max_attempts=5)},
    ],
)
def test_acquisition_policy_changes_identity(
    tmp_path,
    changes,
):
    request = make_request()
    config = make_config(tmp_path)

    changed = replace(
        config,
        acquisition=replace(
            config.acquisition,
            **changes,
        ),
    )

    assert batch_execution_fingerprint(request, config) != batch_execution_fingerprint(
        request, changed
    )


def test_raw_directory_changes_identity(tmp_path):
    request = make_request()
    config = make_config(tmp_path)

    changed = replace(
        config,
        acquisition=replace(
            config.acquisition,
            raw_dir=tmp_path / "other_raw",
        ),
    )

    assert batch_execution_fingerprint(request, config) != batch_execution_fingerprint(
        request, changed
    )


def test_cache_directory_changes_identity(tmp_path):
    request = make_request()
    config = make_config(tmp_path)

    changed = replace(
        config,
        acquisition=replace(
            config.acquisition,
            cache_dir=tmp_path / "other_cache",
        ),
    )

    assert batch_execution_fingerprint(request, config) != batch_execution_fingerprint(
        request, changed
    )


def test_equivalent_numeric_values(tmp_path):
    request = make_request()
    config = make_config(tmp_path)

    first = replace(
        config,
        minimum_interval_seconds=2,
    )

    second = replace(
        config,
        minimum_interval_seconds=2.0,
    )

    assert batch_execution_fingerprint(request, first) == batch_execution_fingerprint(
        request, second
    )


def test_snapshot_selection_changes_identity(
    tmp_path,
):
    request = make_request()
    config = make_config(tmp_path)

    config = replace(
        config,
        acquisition=replace(
            config.acquisition,
            mode=AcquisitionMode.SNAPSHOT_ONLY,
        ),
    )

    changed = replace(
        config,
        snapshot_selection=SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        ),
    )

    assert batch_execution_fingerprint(request, config) != batch_execution_fingerprint(
        request, changed
    )


def test_identity_payload_is_serializable(tmp_path):
    payload = batch_identity_payload(
        make_request(),
        make_config(tmp_path),
    )

    assert canonical_json(payload)
    assert payload["provider"] == "fastf1"


def test_invalid_request_rejected(tmp_path):
    with pytest.raises(FastF1BatchIdentityError):
        batch_execution_fingerprint(
            None,
            make_config(tmp_path),
        )


def test_invalid_config_rejected():
    with pytest.raises(FastF1BatchIdentityError):
        batch_execution_fingerprint(
            make_request(),
            None,
        )


def test_canonical_json_key_order():
    assert canonical_json({"b": 2, "a": 1}) == canonical_json({"a": 1, "b": 2})


def test_canonical_json_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json({"invalid": float("nan")})
