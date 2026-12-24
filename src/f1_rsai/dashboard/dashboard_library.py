"""Historical race library orchestration for F1-RSAI Studio."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
)
from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionManifest,
)
from f1_rsai.data.canonical_collection_store import (
    CanonicalCollectionStore,
)
from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.data.clients.fastf1 import (
    FastF1ClientError,
    FastF1SessionRequest,
)
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    FastF1BatchConfig,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_executor import (
    ProgressCallback,
)
from f1_rsai.data.fastf1_batch_finalize import (
    finalize_batch,
)
from f1_rsai.data.fastf1_batch_identity import (
    batch_execution_fingerprint,
)
from f1_rsai.data.fastf1_batch_manifest import (
    FastF1BatchManifest,
)
from f1_rsai.data.fastf1_batch_manifest_store import (
    FastF1BatchManifestStore,
)
from f1_rsai.data.fastf1_batch_planner import (
    FastF1BatchPlanner,
)
from f1_rsai.data.fastf1_batch_result import (
    FastF1BatchProgress,
    FastF1BatchRaceResult,
)
from f1_rsai.data.fastf1_batch_resume import (
    FastF1ResumableBatchExecutor,
)
from f1_rsai.data.fastf1_canonical_batch import (
    FastF1CanonicalBatch,
)
from f1_rsai.data.fastf1_canonical_replay import (
    FastF1CanonicalReplay,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_offline import (
    FastF1OfflineClient,
)
from f1_rsai.data.fastf1_race_catalog import (
    FastF1RaceCatalog,
)
from f1_rsai.data.fastf1_season_discovery import (
    FastF1SeasonDiscovery,
)
from f1_rsai.data.filesystem_safety import (
    normalize_directory_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"

MAX_LIBRARY_IMPORT_RACES = 64

MAX_RACE_ROUND = 100


class HistoricalLibraryError(RuntimeError):
    """Raised when a historical library operation cannot proceed safely."""


@dataclass(frozen=True, slots=True)
class RaceLibraryPaths:
    """Separate storage locations for historical research artifacts."""

    data_root: Path

    raw_dir: Path

    cache_dir: Path

    canonical_dir: Path

    checkpoint_dir: Path

    acquisition_manifest_dir: Path

    collection_manifest_dir: Path

    @classmethod
    def create(
        cls,
        data_root: Path = DEFAULT_DATA_ROOT,
        canonical_dir: Path | None = None,
    ) -> RaceLibraryPaths:
        """Resolve without creating directories or contacting the provider."""

        root = normalize_directory_path(data_root)

        processed = root / "processed" / "fastf1"

        state = processed / "library"

        raw = normalize_directory_path(root / "raw" / "fastf1")

        cache = normalize_directory_path(root / "cache" / "fastf1")

        canonical = normalize_directory_path(
            canonical_dir if canonical_dir is not None else processed / "canonical"
        )

        checkpoints = normalize_directory_path(state / "checkpoints")

        acquisitions = normalize_directory_path(state / "acquisitions")

        collections = normalize_directory_path(state / "collections")

        directories = (
            raw,
            cache,
            canonical,
            checkpoints,
            acquisitions,
            collections,
        )

        for left, right in combinations(
            directories,
            2,
        ):
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise HistoricalLibraryError(
                    "Historical library storage directories must not overlap."
                )

        return cls(
            data_root=root,
            raw_dir=raw,
            cache_dir=cache,
            canonical_dir=canonical,
            checkpoint_dir=checkpoints,
            acquisition_manifest_dir=acquisitions,
            collection_manifest_dir=collections,
        )

    def as_dict(
        self,
    ) -> dict[str, str]:
        """Return configured library storage locations."""

        return {
            "data_root": str(self.data_root),
            "raw_dir": str(self.raw_dir),
            "cache_dir": str(self.cache_dir),
            "canonical_dir": str(self.canonical_dir),
            "checkpoint_dir": str(self.checkpoint_dir),
            "acquisition_manifest_dir": str(self.acquisition_manifest_dir),
            "collection_manifest_dir": str(self.collection_manifest_dir),
        }


@dataclass(frozen=True, slots=True)
class LibraryImportResult:
    """Acquisition coverage and its optional canonical publication."""

    acquisition: FastF1BatchManifest

    collection: CanonicalCollectionManifest | None

    @property
    def complete(self) -> bool:
        return (
            self.acquisition.complete_success
            and self.collection is not None
            and self.collection.complete
        )

    def as_dict(
        self,
    ) -> dict[str, object]:
        canonical_by_race = (
            {}
            if self.collection is None
            else {entry.race_key: entry.canonical_fingerprint for entry in self.collection.entries}
        )

        return {
            "status": (
                "complete"
                if self.complete
                else ("partial" if self.collection is not None else "incomplete")
            ),
            "complete": self.complete,
            "deployment_authorized": False,
            "acquisition_manifest_fingerprint": (self.acquisition.fingerprint),
            "execution_fingerprint": (self.acquisition.execution_fingerprint),
            "coverage": (self.acquisition.coverage_payload()),
            "collection_fingerprint": (
                None if self.collection is None else self.collection.fingerprint
            ),
            "collection": (None if self.collection is None else self.collection.payload()),
            "races": [
                {
                    "season": entry.request.season,
                    "round_number": entry.request.round,
                    "status": entry.status.value,
                    "failure_kind": (
                        None if entry.failure_kind is None else entry.failure_kind.value
                    ),
                    "snapshot_manifest_sha256": (
                        None if entry.provenance is None else entry.provenance.manifest_sha256
                    ),
                    "canonical_fingerprint": (
                        canonical_by_race.get(
                            (
                                entry.request.season,
                                entry.request.round,
                            )
                        )
                    ),
                }
                for entry in self.acquisition.entries
            ],
        }


def make_batch_config(
    paths: RaceLibraryPaths,
    mode: AcquisitionMode,
) -> FastF1BatchConfig:
    """Construct an explicit, non-destructive acquisition policy."""

    return FastF1BatchConfig(
        acquisition=FastF1AcquisitionConfig(
            mode=mode,
            raw_dir=paths.raw_dir,
            cache_dir=paths.cache_dir,
            force_renew=False,
        ),
        failure_policy=BatchFailurePolicy.CONTINUE,
        minimum_interval_seconds=2.0,
        rate_limit_cooldown_seconds=60.0,
    )


def make_request(
    races: Sequence[FastF1SessionRequest],
) -> FastF1BatchRequest:
    """Validate and bound one historical import request."""

    if not (1 <= len(races) <= MAX_LIBRARY_IMPORT_RACES):
        raise HistoricalLibraryError("An import must contain between 1 and 64 races.")

    for race in races:
        if not isinstance(
            race,
            FastF1SessionRequest,
        ):
            raise HistoricalLibraryError("Invalid historical race identity.")

        if race.round > MAX_RACE_ROUND:
            raise HistoricalLibraryError("Race round exceeds the supported import boundary.")

    return FastF1BatchRequest(races=tuple(races))


def discover_season(
    paths: RaceLibraryPaths,
    season: int,
) -> FastF1RaceCatalog:
    """Explicitly perform provider-backed season discovery."""

    config = FastF1AcquisitionConfig(
        mode=AcquisitionMode.ONLINE,
        raw_dir=paths.raw_dir,
        cache_dir=paths.cache_dir,
        force_renew=False,
    )

    return FastF1SeasonDiscovery(config).discover(season)


def plan_import(
    paths: RaceLibraryPaths,
    request: FastF1BatchRequest,
    mode: AcquisitionMode,
) -> dict[str, object]:
    """Plan acquisition locally without performing provider requests."""

    config = make_batch_config(
        paths,
        mode,
    )

    plan = FastF1BatchPlanner(config).build(request)

    return {
        "mode": mode.value,
        "network_contacted": False,
        "deployment_authorized": False,
        "execution_fingerprint": (
            batch_execution_fingerprint(
                request,
                config,
            )
        ),
        "requested_races": request.race_count,
        "acquisition_count": plan.acquisition_count,
        "reuse_count": plan.reuse_count,
        "missing_count": plan.missing_count,
        "races": [
            {
                "season": item.request.season,
                "round_number": item.request.round,
                "action": item.action.value,
                "snapshot_name": (None if item.reference is None else item.reference.snapshot_name),
            }
            for item in plan.items
        ],
    }


def verify_collection(
    paths: RaceLibraryPaths,
    fingerprint: str,
) -> CanonicalCollectionManifest:
    """Verify collection contents and linked acquisition provenance."""

    canonical_store = CanonicalRaceStore(paths.canonical_dir)

    collection_store = CanonicalCollectionStore(
        paths.collection_manifest_dir,
        canonical_store,
    )

    collection = collection_store.load(
        fingerprint,
        verify_datasets=True,
    )

    acquisition_store = FastF1BatchManifestStore(paths.acquisition_manifest_dir)

    acquisition = acquisition_store.load(
        collection.acquisition_manifest_fingerprint,
        verify_publications=True,
    )

    if acquisition.dataset_fingerprint != collection.acquisition_dataset_fingerprint:
        raise HistoricalLibraryError("Collection acquisition identity mismatch.")

    if acquisition.total_races != collection.requested_races:
        raise HistoricalLibraryError("Collection requested race count mismatch.")

    expected = {
        (
            entry.request.season,
            entry.request.round,
        ): entry.provenance.manifest_sha256
        for entry in acquisition.entries
        if entry.provenance is not None
    }

    actual = {entry.race_key: entry.snapshot_manifest_sha256 for entry in collection.entries}

    if actual != expected:
        raise HistoricalLibraryError("Collection snapshot provenance mismatch.")

    return collection


def import_races(
    paths: RaceLibraryPaths,
    request: FastF1BatchRequest,
    mode: AcquisitionMode,
    *,
    allow_partial: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> LibraryImportResult:
    """Acquire, finalize and publish validated historical race datasets."""

    if type(allow_partial) is not bool:
        raise HistoricalLibraryError("Partial publication policy must be a boolean.")

    request = make_request(request.races)

    config = make_batch_config(
        paths,
        mode,
    )

    executor = FastF1ResumableBatchExecutor(
        config,
        checkpoint_dir=paths.checkpoint_dir,
    )

    result = executor.execute(
        request,
        progress_callback=progress_callback,
    )

    acquisition_store = FastF1BatchManifestStore(paths.acquisition_manifest_dir)

    acquisition, _ = finalize_batch(
        result,
        executor.checkpoint_for(request),
        acquisition_store,
    )

    # Incomplete acquisition must not silently become a
    # complete canonical collection.

    if acquisition.successful_count == 0:
        return LibraryImportResult(
            acquisition=acquisition,
            collection=None,
        )

    if not acquisition.complete_success and not allow_partial:
        return LibraryImportResult(
            acquisition=acquisition,
            collection=None,
        )

    canonical_store = CanonicalRaceStore(paths.canonical_dir)

    offline = FastF1OfflineClient(raw_dir=paths.raw_dir)

    builder = FastF1CanonicalBatch(
        replay=FastF1CanonicalReplay(offline),
        store=canonical_store,
    )

    canonical = builder.build(
        acquisition,
        require_complete=not allow_partial,
    )

    collection_store = CanonicalCollectionStore(
        paths.collection_manifest_dir,
        canonical_store,
    )

    collection_store.save(canonical.manifest)

    verified = verify_collection(
        paths,
        canonical.manifest.fingerprint,
    )

    if verified != canonical.manifest:
        raise HistoricalLibraryError("Verified collection differs from the published collection.")

    return LibraryImportResult(
        acquisition=acquisition,
        collection=verified,
    )


def _race_argument(
    value: str,
) -> FastF1SessionRequest:
    """Parse a SEASON:ROUND command-line race identifier."""

    try:
        parts = value.split(":")

        if len(parts) != 2:
            raise ValueError("Expected SEASON:ROUND.")

        season, round_number = (int(part) for part in parts)

        race = FastF1SessionRequest(
            season,
            round_number,
        )

        if race.round > MAX_RACE_ROUND:
            raise ValueError("Round exceeds the supported boundary.")

        return race

    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a supported race as SEASON:ROUND.") from exc


def _requested_races(
    args: argparse.Namespace,
    paths: RaceLibraryPaths,
    mode: AcquisitionMode,
) -> FastF1BatchRequest:
    """Resolve explicit race selections or an explicitly requested season."""

    if args.race:
        if args.season is not None:
            raise HistoricalLibraryError("--race and --season cannot be combined.")

        return make_request(args.race)

    if args.season is None:
        raise HistoricalLibraryError("--season is required for --round or --all.")

    if getattr(
        args,
        "all",
        False,
    ):
        if mode is not AcquisitionMode.ONLINE:
            raise HistoricalLibraryError("Full-season discovery requires explicit online mode.")

        catalog = discover_season(
            paths,
            args.season,
        )

        return make_request(catalog.requests)

    return make_request(
        tuple(
            FastF1SessionRequest(
                args.season,
                round_number,
            )
            for round_number in args.round
        )
    )


def _print_progress(
    progress: FastF1BatchProgress,
    outcome: FastF1BatchRaceResult,
) -> None:
    """Report acquisition progress separately from JSON output."""

    print(
        f"[{progress.completed}/{progress.total}] "
        f"{outcome.request.season}/"
        f"{outcome.request.round}: "
        f"{outcome.status.value}",
        file=sys.stderr,
        flush=True,
    )


def _print_json(
    payload: dict[str, object],
    *,
    error: bool = False,
) -> None:
    print(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        ),
        file=(sys.stderr if error else sys.stdout),
        flush=True,
    )


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """Historical race library management command line."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="root directory for historical research data",
    )

    parser.add_argument(
        "--canonical-dir",
        type=Path,
        default=None,
        help="optional canonical race directory override",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    discover = commands.add_parser(
        "discover",
        help="discover a season through the FastF1 provider",
    )

    discover.add_argument(
        "--season",
        type=int,
        required=True,
    )

    discover.add_argument(
        "--online",
        action="store_true",
        required=True,
        help="explicitly authorize online schedule discovery",
    )

    for command in (
        "plan",
        "import",
    ):
        subparser = commands.add_parser(command)

        subparser.add_argument(
            "--season",
            type=int,
            default=None,
        )

        selectors = subparser.add_mutually_exclusive_group(required=True)

        selectors.add_argument(
            "--round",
            type=int,
            action="append",
            help="repeat to select multiple rounds in one season",
        )

        selectors.add_argument(
            "--race",
            type=_race_argument,
            action="append",
            help="repeat SEASON:ROUND for multi-season acquisition",
        )

        if command == "import":
            selectors.add_argument(
                "--all",
                action="store_true",
                help="discover and import the selected season",
            )

            subparser.add_argument(
                "--allow-partial",
                action="store_true",
                help="publish successful races when coverage is incomplete",
            )

        subparser.add_argument(
            "--mode",
            choices=tuple(mode.value for mode in AcquisitionMode),
            default=AcquisitionMode.SNAPSHOT_ONLY.value,
        )

    commands.add_parser(
        "catalog",
        help="inspect the validated local canonical race catalog",
    )

    inspect = commands.add_parser(
        "inspect",
        help="verify a published historical collection",
    )

    inspect.add_argument(
        "--fingerprint",
        required=True,
    )

    args = parser.parse_args(argv)

    try:
        paths = RaceLibraryPaths.create(
            args.data_root,
            args.canonical_dir,
        )

        if args.command == "discover":
            catalog = discover_season(
                paths,
                args.season,
            )

            _print_json(
                {
                    "source": "fastf1",
                    "season": args.season,
                    "race_count": len(catalog.events),
                    "schedule_discovery": True,
                    "races": [
                        {
                            "season": event.season,
                            "round_number": event.round_number,
                            "event_name": event.event_name,
                            "country": event.country,
                            "location": event.location,
                            "scheduled_at": event.scheduled_at.isoformat(),
                        }
                        for event in catalog.events
                    ],
                }
            )

            return 0

        if args.command == "catalog":
            library = HistoricalRaceLibrary(paths.canonical_dir)

            _print_json(library.catalog_payload())

            return 0

        if args.command == "inspect":
            collection = verify_collection(
                paths,
                args.fingerprint,
            )

            _print_json(
                {
                    "verified": True,
                    "fingerprint": collection.fingerprint,
                    "collection": collection.payload(),
                    "deployment_authorized": False,
                }
            )

            return 0

        mode = AcquisitionMode(args.mode)

        request = _requested_races(
            args,
            paths,
            mode,
        )

        if args.command == "plan":
            _print_json(
                plan_import(
                    paths,
                    request,
                    mode,
                )
            )

            return 0

        result = import_races(
            paths,
            request,
            mode,
            allow_partial=args.allow_partial,
            progress_callback=_print_progress,
        )

        _print_json(result.as_dict())

        return 0 if result.complete else 2

    except KeyboardInterrupt:
        _print_json(
            {
                "error": "Historical library operation interrupted.",
                "checkpoint_recovery": ("Durable import checkpoints are retained when present."),
            },
            error=True,
        )

        return 130

    except FastF1ClientError as exc:
        _print_json(
            {
                "error": "FastF1 provider operation failed.",
                "failure_kind": exc.kind.value,
                "attempts": exc.attempts,
                "retryable": exc.retryable,
            },
            error=True,
        )

        return 1

    except HistoricalLibraryError as exc:
        _print_json(
            {
                "error": str(exc),
            },
            error=True,
        )

        return 2

    except (
        OSError,
        ValueError,
        RuntimeError,
    ) as exc:
        _print_json(
            {
                "error": "Historical library operation could not complete.",
                "error_type": type(exc).__name__,
            },
            error=True,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
