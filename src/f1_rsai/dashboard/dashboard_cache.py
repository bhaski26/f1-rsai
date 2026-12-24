"""Bounded, thread-safe, single-flight cache for dashboard research."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Lock, get_ident
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class DashboardWorkBusyError(RuntimeError):
    """All distinct-work slots are currently occupied."""


@dataclass(frozen=True, slots=True)
class CacheStatistics:
    """Immutable snapshot of cache activity."""

    capacity: int
    max_in_flight: int
    entries: int
    in_flight: int
    hits: int
    misses: int
    shared: int
    rejected: int
    evictions: int
    failures: int


@dataclass(slots=True)
class _Flight(Generic[V]):
    """Internal representation of one active calculation."""

    future: Future[V]
    owner_thread: int
    cache_result: bool = True


class SingleFlightCache(Generic[K, V]):
    """Cache successful values with bounded concurrent producers.

    Values are retained using least-recently-used eviction.

    Concurrent requests for an identical key share one calculation.

    Distinct computations are rejected when the configured work
    capacity has been exhausted.

    Mutable cached values must be copied at public API boundaries.
    """

    def __init__(
        self,
        *,
        max_entries: int,
        max_in_flight: int,
    ) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("Cache capacity must be a positive integer.")

        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError("Work capacity must be a positive integer.")

        self._max_entries = max_entries
        self._max_in_flight = max_in_flight

        self._values: OrderedDict[K, V] = OrderedDict()

        self._flights: dict[K, _Flight[V]] = {}

        self._lock = Lock()

        self._hits = 0
        self._misses = 0
        self._shared = 0
        self._rejected = 0
        self._evictions = 0
        self._failures = 0

    def get_or_compute(
        self,
        key: K,
        factory: Callable[[], V],
    ) -> V:
        """Reuse a result or join one producer for this key."""

        with self._lock:
            if key in self._values:
                self._hits += 1

                self._values.move_to_end(key)

                return self._values[key]

            flight = self._flights.get(key)

            owner = flight is None

            if flight is None:
                if len(self._flights) >= self._max_in_flight:
                    self._rejected += 1

                    raise DashboardWorkBusyError("Historical analysis is busy; " "retry shortly.")

                flight = _Flight(
                    Future[V](),
                    get_ident(),
                )

                self._flights[key] = flight

                self._misses += 1

            else:
                if flight.owner_thread == get_ident():
                    raise RuntimeError("Recursive computation of " "the same cache key.")

                self._shared += 1

        # Never wait for a producer while holding
        # the cache lock.
        if not owner:
            return flight.future.result()

        # Only the producer executes the factory.
        try:
            value = factory()

        except BaseException as exc:
            with self._lock:
                self._failures += 1

                del self._flights[key]

                flight.future.set_exception(exc)

            raise

        with self._lock:
            if flight.cache_result:
                self._values[key] = value

                self._values.move_to_end(key)

                while len(self._values) > self._max_entries:
                    self._values.popitem(last=False)

                    self._evictions += 1

            del self._flights[key]

            flight.future.set_result(value)

        return value

    def discard_where(
        self,
        predicate: Callable[[K], bool],
    ) -> None:
        """Invalidate matching entries without cancelling callers.

        Matching in-flight computations may finish, but their
        results are not published into the cache.
        """

        with self._lock:
            for key in tuple(self._values):
                if predicate(key):
                    del self._values[key]

            for key, flight in self._flights.items():
                if predicate(key):
                    flight.cache_result = False

    def statistics(self) -> CacheStatistics:
        """Return a consistent activity snapshot."""

        with self._lock:
            return CacheStatistics(
                capacity=self._max_entries,
                max_in_flight=(self._max_in_flight),
                entries=len(self._values),
                in_flight=len(self._flights),
                hits=self._hits,
                misses=self._misses,
                shared=self._shared,
                rejected=self._rejected,
                evictions=self._evictions,
                failures=self._failures,
            )
