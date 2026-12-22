from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from f1_rsai.data.clients.fastf1 import FastF1SessionRequest
from f1_rsai.data.fastf1_batch_contract import (
    BatchFailurePolicy,
    ExistingSnapshotPolicy,
    FastF1BatchConfig,
    FastF1BatchConfigurationError,
    FastF1BatchRequest,
)
from f1_rsai.data.fastf1_batch_planner import (
    BatchAction,
    FastF1BatchPlan,
    FastF1BatchPlanItem,
    FastF1BatchPlanner,
    FastF1BatchPlanningError,
)
from f1_rsai.data.fastf1_config import (
    AcquisitionMode,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_race_catalog import (
    FastF1RaceCatalog,
    FastF1RaceCatalogError,
    FastF1RaceEvent,
)
from f1_rsai.data.fastf1_snapshot_catalog import (
    SnapshotSelection,
    SnapshotSelectionMode,
)
from f1_rsai.data.fastf1_snapshot_errors import (
    FastF1SnapshotStorageError,
)


def make_event(
    season=2024,
    round_number=4,
    **overrides,
):
    values = {
        "season": season,
        "round_number": round_number,
        "event_name": "Japanese Grand Prix",
        "country": "Japan",
        "location": "Suzuka",
        "scheduled_at": datetime(
            season,
            4,
            7,
            5,
            tzinfo=UTC,
        ),
    }

    values.update(overrides)

    return FastF1RaceEvent(**values)


def make_config(
    tmp_path,
    mode=AcquisitionMode.ONLINE,
    **overrides,
):
    acquisition = FastF1AcquisitionConfig(
        mode=mode,
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
    )

    return FastF1BatchConfig(
        acquisition=acquisition,
        **overrides,
    )


def publish_reference(
    tmp_path,
    season=2024,
    round_number=4,
    name="retrieved_20261215T074806000729Z",
):
    directory = tmp_path / "raw" / f"{season}_{round_number}_race" / name

    directory.mkdir(parents=True)

    # Structural catalog fixture only.
    # Actual snapshot validation belongs to execution.
    (directory / "manifest.json").write_text(
        "{}",
        encoding="utf-8",
    )

    return directory


def test_event_identity():
    event = make_event()

    assert event.request == FastF1SessionRequest(
        season=2024,
        round=4,
    )

    assert event.race_key == "2024_4_race"


@pytest.mark.parametrize(
    "field,value",
    [
        ("event_name", ""),
        ("country", " "),
        ("location", None),
        ("season", 2017),
        ("round_number", 0),
        ("round_number", True),
        ("scheduled_at", "2024-04-07"),
        ("scheduled_at", datetime(2024, 4, 7, tzinfo=UTC).replace(tzinfo=None)),
        ("scheduled_at", datetime(2023, 4, 7, tzinfo=UTC)),
    ],
)
def test_invalid_event(field, value):
    with pytest.raises(ValueError):
        make_event(**{field: value})


def test_event_normalizes_strings():
    event = make_event(
        event_name=" Japanese Grand Prix ",
        country=" Japan ",
    )

    assert event.event_name == "Japanese Grand Prix"
    assert event.country == "Japan"


def test_catalog_orders_events():
    first = make_event(2023, 1)
    second = make_event(2024, 1)
    third = make_event(2024, 4)

    catalog = FastF1RaceCatalog(events=(third, first, second))

    assert catalog.events == (
        first,
        second,
        third,
    )

    assert catalog.seasons == (2023, 2024)


def test_catalog_duplicate_rejected():
    event = make_event()

    with pytest.raises(FastF1RaceCatalogError):
        FastF1RaceCatalog(events=(event, event))


def test_catalog_invalid_event_rejected():
    with pytest.raises(FastF1RaceCatalogError):
        FastF1RaceCatalog(events=(None,))


def test_catalog_requires_tuple():
    with pytest.raises(FastF1RaceCatalogError):
        FastF1RaceCatalog(events=[])


def test_empty_catalog():
    catalog = FastF1RaceCatalog(events=())

    assert catalog.seasons == ()
    assert catalog.requests == ()


def test_catalog_season_filter():
    first = make_event(2023)
    second = make_event(2024)

    catalog = FastF1RaceCatalog(events=(first, second))

    assert catalog.for_season(2024).events == (second,)


def test_catalog_get():
    event = make_event()

    catalog = FastF1RaceCatalog(events=(event,))

    assert catalog.get(event.request) == event


def test_catalog_missing_race():
    catalog = FastF1RaceCatalog(events=())

    with pytest.raises(FastF1RaceCatalogError):
        catalog.get(FastF1SessionRequest(2024, 4))


def test_catalog_cutoff():
    event = make_event()

    catalog = FastF1RaceCatalog(events=(event,))

    assert catalog.before(event.scheduled_at).events == ()

    assert catalog.before(event.scheduled_at + timedelta(seconds=1)).events == (event,)


def test_catalog_rejects_naive_cutoff():
    catalog = FastF1RaceCatalog(events=())

    with pytest.raises(FastF1RaceCatalogError):
        catalog.before(datetime(2024, 1, 1, tzinfo=UTC).replace(tzinfo=None))


def test_batch_request_order():
    first = FastF1SessionRequest(2023, 1)
    second = FastF1SessionRequest(2024, 4)

    request = FastF1BatchRequest(races=(second, first))

    assert request.races == (
        first,
        second,
    )

    assert request.seasons == (2023, 2024)
    assert request.race_count == 2


@pytest.mark.parametrize(
    "races",
    [
        (),
        [],
        (None,),
        (
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2024, 4),
        ),
    ],
)
def test_invalid_batch_request(races):
    with pytest.raises(FastF1BatchConfigurationError):
        FastF1BatchRequest(races=races)


def test_batch_size_limit():
    races = tuple(FastF1SessionRequest(2024, number) for number in range(1, 1002))

    with pytest.raises(FastF1BatchConfigurationError):
        FastF1BatchRequest(races=races)


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        True,
        "2",
        3601,
    ],
)
def test_invalid_interval(tmp_path, value):
    with pytest.raises(FastF1BatchConfigurationError):
        make_config(
            tmp_path,
            minimum_interval_seconds=value,
        )


def test_invalid_cooldown(tmp_path):
    with pytest.raises(FastF1BatchConfigurationError):
        make_config(
            tmp_path,
            rate_limit_cooldown_seconds=0,
        )


def test_batch_rejects_force_renew(tmp_path):
    acquisition = FastF1AcquisitionConfig(
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        force_renew=True,
    )

    with pytest.raises(FastF1BatchConfigurationError):
        FastF1BatchConfig(acquisition=acquisition)


def test_invalid_failure_policy(tmp_path):
    with pytest.raises(FastF1BatchConfigurationError):
        make_config(
            tmp_path,
            failure_policy="continue",
        )


def test_stop_policy(tmp_path):
    config = make_config(
        tmp_path,
        failure_policy=BatchFailurePolicy.STOP,
    )

    assert config.failure_policy is BatchFailurePolicy.STOP


def test_snapshot_only_rejects_refresh(tmp_path):
    with pytest.raises(FastF1BatchConfigurationError):
        make_config(
            tmp_path,
            AcquisitionMode.SNAPSHOT_ONLY,
            existing_snapshot_policy=(ExistingSnapshotPolicy.REFRESH),
        )


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.ONLINE,
        AcquisitionMode.CACHE_ONLY,
    ],
)
def test_non_snapshot_mode_rejects_selection(
    tmp_path,
    mode,
):
    with pytest.raises(FastF1BatchConfigurationError):
        make_config(
            tmp_path,
            mode,
            snapshot_selection=SnapshotSelection(),
        )


@pytest.mark.parametrize(
    "mode",
    list(AcquisitionMode),
)
def test_existing_snapshot_reused(tmp_path, mode):
    directory = publish_reference(tmp_path)

    config = make_config(tmp_path, mode)

    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    plan = FastF1BatchPlanner(config).build(request)

    assert plan.reuse_count == 1
    assert plan.acquisition_count == 0
    assert plan.missing_count == 0

    reference = plan.items[0].reference

    assert reference is not None
    assert reference.directory == directory


@pytest.mark.parametrize(
    "mode,expected",
    [
        (
            AcquisitionMode.ONLINE,
            BatchAction.ACQUIRE,
        ),
        (
            AcquisitionMode.CACHE_ONLY,
            BatchAction.ACQUIRE,
        ),
        (
            AcquisitionMode.SNAPSHOT_ONLY,
            BatchAction.MISSING,
        ),
    ],
)
def test_missing_snapshot_action(
    tmp_path,
    mode,
    expected,
):
    config = make_config(tmp_path, mode)

    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    plan = FastF1BatchPlanner(config).build(request)

    assert plan.items[0].action is expected

    assert not Path(config.acquisition.raw_dir).exists()

    assert not Path(config.acquisition.cache_dir).exists()


@pytest.mark.parametrize(
    "mode",
    [
        AcquisitionMode.ONLINE,
        AcquisitionMode.CACHE_ONLY,
    ],
)
def test_refresh_requires_acquisition(
    tmp_path,
    mode,
):
    publish_reference(tmp_path)

    config = make_config(
        tmp_path,
        mode,
        existing_snapshot_policy=(ExistingSnapshotPolicy.REFRESH),
    )

    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    plan = FastF1BatchPlanner(config).build(request)

    assert plan.acquisition_count == 1
    assert plan.reuse_count == 0


def test_mixed_multi_season_plan(tmp_path):
    publish_reference(tmp_path)

    config = make_config(tmp_path)

    request = FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2023, 1),
            FastF1SessionRequest(2024, 5),
        )
    )

    plan = FastF1BatchPlanner(config).build(request)

    assert plan.acquisition_count == 2
    assert plan.reuse_count == 1
    assert plan.missing_count == 0

    assert tuple(item.action for item in plan.items) == (
        BatchAction.ACQUIRE,
        BatchAction.REUSE,
        BatchAction.ACQUIRE,
    )


def test_as_of_selection(tmp_path):
    first = publish_reference(tmp_path)

    publish_reference(
        tmp_path,
        name="retrieved_20261216T074806000729Z",
    )

    config = make_config(
        tmp_path,
        AcquisitionMode.SNAPSHOT_ONLY,
        snapshot_selection=SnapshotSelection(
            mode=SnapshotSelectionMode.AS_OF,
            timestamp=datetime(
                2026,
                12,
                15,
                12,
                tzinfo=UTC,
            ),
        ),
    )

    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    plan = FastF1BatchPlanner(config).build(request)

    reference = plan.items[0].reference

    assert reference is not None
    assert reference.directory == first


def test_invalid_storage_not_treated_as_missing(
    tmp_path,
):
    directory = publish_reference(tmp_path)

    (directory / "manifest.json").unlink()

    config = make_config(tmp_path)

    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    with pytest.raises(FastF1SnapshotStorageError):
        FastF1BatchPlanner(config).build(request)


def test_reuse_requires_reference():
    with pytest.raises(FastF1BatchPlanningError):
        FastF1BatchPlanItem(
            request=FastF1SessionRequest(2024, 4),
            action=BatchAction.REUSE,
        )


def test_plan_rejects_missing_items():
    request = FastF1BatchRequest(races=(FastF1SessionRequest(2024, 4),))

    with pytest.raises(FastF1BatchPlanningError):
        FastF1BatchPlan(
            request=request,
            items=(),
        )


def test_planning_is_deterministic(tmp_path):
    publish_reference(tmp_path)

    config = make_config(tmp_path)

    request = FastF1BatchRequest(
        races=(
            FastF1SessionRequest(2024, 4),
            FastF1SessionRequest(2023, 1),
        )
    )

    planner = FastF1BatchPlanner(config)

    assert planner.build(request) == planner.build(request)
