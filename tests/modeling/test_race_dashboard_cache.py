"""Bounded computation caching and concurrency regression tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from test_race_dashboard_library_refresh import (
    make_dataset,
)

from f1_rsai.dashboard.dashboard_cache import (
    DashboardWorkBusyError,
    SingleFlightCache,
)
from f1_rsai.dashboard.dashboard_contract import (
    DashboardError,
)
from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
)
from f1_rsai.dashboard.dashboard_server import (
    DashboardRequestHandler,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)


def wait_for_shared(
    cache: SingleFlightCache[str, int],
    expected: int,
) -> None:
    """Wait for deterministic follower registration."""

    deadline = monotonic() + 5.0

    while cache.statistics().shared < expected and monotonic() < deadline:
        sleep(0.01)

    assert cache.statistics().shared >= expected


@pytest.mark.parametrize(
    ("entries", "in_flight"),
    [
        (0, 1),
        (1, 0),
        (-1, 1),
        (1, -1),
        (True, 1),
        (1, False),
    ],
)
def test_invalid_cache_configuration(
    entries: int,
    in_flight: int,
) -> None:
    with pytest.raises(ValueError):
        SingleFlightCache[str, int](
            max_entries=entries,
            max_in_flight=in_flight,
        )


def test_cache_hit_avoids_recalculation() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    factory = Mock(return_value=42)

    assert (
        cache.get_or_compute(
            "race",
            factory,
        )
        == 42
    )

    assert (
        cache.get_or_compute(
            "race",
            factory,
        )
        == 42
    )

    factory.assert_called_once_with()

    stats = cache.statistics()

    assert stats.entries == 1
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.in_flight == 0


def test_lru_eviction() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    assert (
        cache.get_or_compute(
            "a",
            lambda: 1,
        )
        == 1
    )

    assert (
        cache.get_or_compute(
            "b",
            lambda: 2,
        )
        == 2
    )

    # Make a the most recently used entry.
    assert (
        cache.get_or_compute(
            "a",
            lambda: 100,
        )
        == 1
    )

    assert (
        cache.get_or_compute(
            "c",
            lambda: 3,
        )
        == 3
    )

    assert cache.statistics().entries == 2

    assert cache.statistics().evictions == 1

    # b should have been evicted.
    assert (
        cache.get_or_compute(
            "b",
            lambda: 20,
        )
        == 20
    )


def test_identical_requests_share_one_producer() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=4,
        max_in_flight=1,
    )

    entered = Event()
    release = Event()

    def calculate() -> int:
        entered.set()

        if not release.wait(10):
            raise RuntimeError("Test producer timed out.")

        return 42

    factory = Mock(side_effect=calculate)

    with ThreadPoolExecutor(max_workers=4) as executor:
        first = executor.submit(
            cache.get_or_compute,
            "race",
            factory,
        )

        try:
            assert entered.wait(5)

            followers = [
                executor.submit(
                    cache.get_or_compute,
                    "race",
                    factory,
                )
                for _ in range(3)
            ]

            wait_for_shared(
                cache,
                expected=3,
            )

            assert cache.statistics().in_flight == 1

        finally:
            release.set()

        assert first.result(timeout=5) == 42

        assert [request.result(timeout=5) for request in followers] == [42, 42, 42]

    factory.assert_called_once_with()

    stats = cache.statistics()

    assert stats.shared == 3
    assert stats.misses == 1
    assert stats.in_flight == 0


def test_distinct_work_capacity_is_bounded() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=4,
        max_in_flight=1,
    )

    cache.get_or_compute(
        "existing",
        lambda: 7,
    )

    entered = Event()
    release = Event()

    def calculate() -> int:
        entered.set()

        if not release.wait(10):
            raise RuntimeError("Test producer timed out.")

        return 9

    with ThreadPoolExecutor(max_workers=1) as executor:
        request = executor.submit(
            cache.get_or_compute,
            "active",
            calculate,
        )

        try:
            assert entered.wait(5)

            with pytest.raises(DashboardWorkBusyError):
                cache.get_or_compute(
                    "another",
                    lambda: 100,
                )

            # Existing cached values remain accessible.
            assert (
                cache.get_or_compute(
                    "existing",
                    lambda: 100,
                )
                == 7
            )

            assert cache.statistics().rejected == 1

        finally:
            release.set()

        assert request.result(timeout=5) == 9

    assert (
        cache.get_or_compute(
            "another",
            lambda: 100,
        )
        == 100
    )


def test_failed_computations_are_not_cached() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    def fail() -> int:
        raise ValueError("Calculation failed.")

    with pytest.raises(
        ValueError,
        match="Calculation failed",
    ):
        cache.get_or_compute(
            "race",
            fail,
        )

    stats = cache.statistics()

    assert stats.failures == 1
    assert stats.entries == 0
    assert stats.in_flight == 0

    assert (
        cache.get_or_compute(
            "race",
            lambda: 20,
        )
        == 20
    )


def test_failure_is_propagated_to_shared_requests() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    entered = Event()
    release = Event()

    def calculate() -> int:
        entered.set()

        if not release.wait(10):
            raise RuntimeError("Test producer timed out.")

        raise ValueError("Shared calculation failed.")

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            cache.get_or_compute,
            "race",
            calculate,
        )

        try:
            assert entered.wait(5)

            second = executor.submit(
                cache.get_or_compute,
                "race",
                lambda: 100,
            )

            wait_for_shared(
                cache,
                expected=1,
            )

        finally:
            release.set()

        for request in (
            first,
            second,
        ):
            with pytest.raises(
                ValueError,
                match="Shared calculation failed",
            ):
                request.result(timeout=5)

    assert cache.statistics().entries == 0
    assert cache.statistics().in_flight == 0
    assert cache.statistics().failures == 1

    assert (
        cache.get_or_compute(
            "race",
            lambda: 15,
        )
        == 15
    )


def test_selective_invalidation() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=4,
        max_in_flight=1,
    )

    cache.get_or_compute(
        "a",
        lambda: 1,
    )

    cache.get_or_compute(
        "b",
        lambda: 2,
    )

    cache.discard_where(lambda key: key == "a")

    assert cache.statistics().entries == 1

    assert (
        cache.get_or_compute(
            "b",
            lambda: 200,
        )
        == 2
    )

    assert (
        cache.get_or_compute(
            "a",
            lambda: 100,
        )
        == 100
    )


def test_invalidation_during_computation() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    entered = Event()
    release = Event()

    def calculate() -> int:
        entered.set()

        if not release.wait(10):
            raise RuntimeError("Test producer timed out.")

        return 42

    with ThreadPoolExecutor(max_workers=1) as executor:
        request = executor.submit(
            cache.get_or_compute,
            "race",
            calculate,
        )

        try:
            assert entered.wait(5)

            cache.discard_where(lambda key: key == "race")

        finally:
            release.set()

        # Existing callers can complete.
        assert request.result(timeout=5) == 42

    # Invalidated work must not populate the cache.
    assert cache.statistics().entries == 0

    assert (
        cache.get_or_compute(
            "race",
            lambda: 100,
        )
        == 100
    )


def test_recursive_same_key_fails_without_deadlock() -> None:
    cache = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    def recursive() -> int:
        return cache.get_or_compute(
            "race",
            lambda: 100,
        )

    with pytest.raises(
        RuntimeError,
        match="Recursive computation",
    ):
        cache.get_or_compute(
            "race",
            recursive,
        )

    assert cache.statistics().in_flight == 0

    assert (
        cache.get_or_compute(
            "race",
            lambda: 25,
        )
        == 25
    )


def test_cache_instances_are_independent() -> None:
    first = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    second = SingleFlightCache[str, int](
        max_entries=2,
        max_in_flight=1,
    )

    assert (
        first.get_or_compute(
            "race",
            lambda: 1,
        )
        == 1
    )

    assert (
        second.get_or_compute(
            "race",
            lambda: 2,
        )
        == 2
    )

    assert first.statistics().hits == 0
    assert second.statistics().hits == 0


def create_library(
    tmp_path: Path,
) -> tuple[HistoricalRaceLibrary, Path]:
    store = CanonicalRaceStore(tmp_path / "canonical")

    path = store.save(make_dataset())

    library = HistoricalRaceLibrary(store.directory)

    return library, path


def test_replay_journal_is_reused(
    tmp_path: Path,
) -> None:
    library, path = create_library(tmp_path)

    first = library._replay_for(path.stem)

    second = library._replay_for(path.stem)

    assert first is second

    stats = library.cache_statistics()["replays"]

    assert stats.entries == 1
    assert stats.misses == 1
    assert stats.hits == 1


def test_replay_frame_cache_isolated_from_callers(
    tmp_path: Path,
) -> None:
    library, path = create_library(tmp_path)

    result = {
        "deployment_authorized": False,
        "drivers": [
            {
                "driver_id": "test_driver",
                "position": 1,
            }
        ],
    }

    with patch.object(
        library,
        "_compute_replay_frame",
        return_value=result,
    ) as compute:
        first = library.replay_frame_payload(
            path.stem,
            2,
        )

        first["drivers"][0]["position"] = 99

        second = library.replay_frame_payload(
            path.stem,
            2,
        )

        assert second["drivers"][0]["position"] == 1

        compute.assert_called_once_with(
            path.stem,
            2,
        )

    stats = library.cache_statistics()["frames"]

    assert stats.entries == 1
    assert stats.hits == 1
    assert stats.misses == 1


def test_counterfactual_results_are_independent(
    tmp_path: Path,
) -> None:
    library, path = create_library(tmp_path)

    result = {
        "deployment_authorized": False,
        "eligible": True,
        "report": {"alternatives": [{"name": "test alternative"}]},
    }

    with patch.object(
        library,
        "_compute_counterfactual",
        return_value=result,
    ) as compute:
        first = library.counterfactual_payload(
            path.stem,
            "test_driver",
            2,
        )

        first["report"]["alternatives"].clear()

        second = library.counterfactual_payload(
            path.stem,
            "test_driver",
            2,
        )

        assert len(second["report"]["alternatives"]) == 1

        compute.assert_called_once_with(
            path.stem,
            "test_driver",
            2,
        )

    stats = library.cache_statistics()["counterfactuals"]

    assert stats.entries == 1
    assert stats.misses == 1
    assert stats.hits == 1


def test_archive_removal_invalidates_all_caches(
    tmp_path: Path,
) -> None:
    library, path = create_library(tmp_path)

    library._replay_for(path.stem)

    with (
        patch.object(
            library,
            "_compute_replay_frame",
            return_value={"deployment_authorized": False},
        ),
        patch.object(
            library,
            "_compute_counterfactual",
            return_value={
                "deployment_authorized": False,
                "eligible": False,
            },
        ),
    ):
        library.replay_frame_payload(
            path.stem,
            2,
        )

        library.counterfactual_payload(
            path.stem,
            "test_driver",
            2,
        )

    assert all(item.entries == 1 for item in library.cache_statistics().values())

    path.unlink()

    assert library.catalog_payload()["sessions"] == []

    assert all(item.entries == 0 for item in library.cache_statistics().values())

    with pytest.raises(DashboardError):
        library.replay_frame_payload(
            path.stem,
            2,
        )

    with pytest.raises(DashboardError):
        library.counterfactual_payload(
            path.stem,
            "test_driver",
            2,
        )


def test_frame_validation_precedes_cache_lookup(
    tmp_path: Path,
) -> None:
    library, path = create_library(tmp_path)

    with patch.object(
        library,
        "_compute_replay_frame",
        return_value={
            "deployment_authorized": False,
            "lap": 1,
        },
    ) as compute:
        library.replay_frame_payload(
            path.stem,
            1,
        )

        with pytest.raises(DashboardError):
            library.replay_frame_payload(
                path.stem,
                True,
            )

        with pytest.raises(DashboardError):
            library.replay_frame_payload(
                path.stem,
                999,
            )

        compute.assert_called_once()


@pytest.mark.parametrize(
    ("handler_method", "operation", "query"),
    [
        (
            "_historical_replay",
            "replay_frame_payload",
            "digest=" + "a" * 64 + "&lap=2",
        ),
        (
            "_historical_counterfactual",
            "counterfactual_payload",
            "digest=" + "a" * 64 + "&driver_id=test_driver&lap=2",
        ),
    ],
)
def test_http_capacity_returns_service_unavailable(
    handler_method: str,
    operation: str,
    query: str,
) -> None:
    handler = Mock(spec=DashboardRequestHandler)

    historical = Mock(spec=HistoricalRaceLibrary)

    getattr(
        historical,
        operation,
    ).side_effect = DashboardWorkBusyError("Capacity exhausted.")

    server = SimpleNamespace(historical_library=historical)

    method = getattr(
        DashboardRequestHandler,
        handler_method,
    )

    method(
        handler,
        server,
        query,
    )

    handler._error.assert_called_once_with(
        503,
        "Historical analysis is busy; retry shortly.",
    )

    handler._send.assert_not_called()
