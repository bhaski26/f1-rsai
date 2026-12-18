from pathlib import Path

import pytest

from f1_rsai.data.fastf1_cache_cleanup import (
    HTTP_CACHE_FILENAME,
    HTTP_CACHE_SIDECAR_FILENAMES,
    STAGE_TWO_FILENAMES,
    CacheFileKind,
    FastF1CleanupError,
    build_cleanup_plan,
    classify_cache_file,
    validate_cleanup_candidate,
)

SESSION_DIRECTORY = Path("2024/2024-04-07_Japanese_Grand_Prix/2024-04-07_Race")


def create_file(root, relative_path, content=b"12345"):
    path = root / relative_path

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(content)

    return path


@pytest.mark.parametrize(
    "filename",
    sorted(STAGE_TWO_FILENAMES - {"season_schedule.ff1pkl"}),
)
def test_recognized_session_cache_files(filename):
    path = SESSION_DIRECTORY / filename

    assert classify_cache_file(path) == (CacheFileKind.STAGE_TWO)


def test_stage_two_filename_inventory():
    assert len(STAGE_TWO_FILENAMES) == 12


def test_recognized_season_cache():
    path = Path("2024/season_schedule.ff1pkl")

    assert classify_cache_file(path) == (CacheFileKind.STAGE_TWO)


def test_http_database_classification():
    assert classify_cache_file(Path(HTTP_CACHE_FILENAME)) == CacheFileKind.HTTP_DATABASE


@pytest.mark.parametrize(
    "filename",
    sorted(HTTP_CACHE_SIDECAR_FILENAMES),
)
def test_http_sidecar_classification(filename):
    assert classify_cache_file(Path(filename)) == CacheFileKind.HTTP_SIDECAR


@pytest.mark.parametrize(
    "path",
    [
        "notes.txt",
        "driver_info.ff1pkl",
        "backup.ff1pkl",
        "2024/driver_info.ff1pkl",
        "2024/unknown.ff1pkl",
        "2017/season_schedule.ff1pkl",
        "year/season_schedule.ff1pkl",
        "2024/backup/driver_info.ff1pkl",
        "2024/2024-04-07_Japanese_Grand_Prix/driver_info.ff1pkl",
        "2024/2024-04-07_GP/2024-04-07_Race/notes.txt",
        "2024/2024-04-07_GP/2024-04-07_Race/custom.ff1pkl",
        "2024/2024-04-07_GP/2024-04-07_Race/season_schedule.ff1pkl",
        "2024/2024-02-30_GP/2024-04-07_Race/driver_info.ff1pkl",
        "2024/2023-04-07_GP/2024-04-07_Race/driver_info.ff1pkl",
        "2024/2024-04-07_GP/2025-04-07_Race/driver_info.ff1pkl",
        "2024/2024-04-07_/2024-04-07_Race/driver_info.ff1pkl",
        "2024/fastf1_http_cache.sqlite",
        "../fastf1_http_cache.sqlite",
        ".f1-rsai-cache-owner",
    ],
)
def test_unknown_files_are_not_classified_as_cache(path):
    assert classify_cache_file(Path(path)) == CacheFileKind.UNKNOWN


def test_absolute_path_is_not_classified(tmp_path):
    assert classify_cache_file(tmp_path / HTTP_CACHE_FILENAME) == CacheFileKind.UNKNOWN


def test_empty_cleanup_plan(tmp_path):
    plan = build_cleanup_plan(
        tmp_path,
        [],
    )

    assert plan.candidate_count == 0
    assert plan.candidate_bytes == 0
    assert plan.preserved_count == 0


def test_shallow_cleanup_plan(tmp_path):
    stage_two = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
        b"12345",
    )

    database = create_file(
        tmp_path,
        HTTP_CACHE_FILENAME,
        b"1234567890",
    )

    unknown = create_file(
        tmp_path,
        "notes.txt",
        b"preserve",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [stage_two, database, unknown],
        deep=False,
    )

    assert plan.candidate_count == 1
    assert plan.candidate_bytes == 5
    assert plan.preserved_count == 2

    assert plan.candidates[0].relative_path == (SESSION_DIRECTORY / "driver_info.ff1pkl")

    assert stage_two.exists()
    assert database.exists()
    assert unknown.exists()


def test_deep_cleanup_plan(tmp_path):
    stage_two = create_file(
        tmp_path,
        SESSION_DIRECTORY / "weather_data.ff1pkl",
        b"12345",
    )

    database = create_file(
        tmp_path,
        HTTP_CACHE_FILENAME,
        b"1234567890",
    )

    sidecar = create_file(
        tmp_path,
        "fastf1_http_cache.sqlite-wal",
        b"123",
    )

    unknown = create_file(
        tmp_path,
        "important.txt",
        b"preserve",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [stage_two, database, sidecar, unknown],
        deep=True,
    )

    assert plan.candidate_count == 3
    assert plan.candidate_bytes == 18
    assert plan.preserved_count == 1

    assert plan.preserved_files == (Path("important.txt"),)

    assert all(
        path.exists()
        for path in (
            stage_two,
            database,
            sidecar,
            unknown,
        )
    )


def test_shallow_cleanup_preserves_http_sidecars(tmp_path):
    files = [create_file(tmp_path, filename) for filename in HTTP_CACHE_SIDECAR_FILENAMES]

    plan = build_cleanup_plan(
        tmp_path,
        files,
        deep=False,
    )

    assert plan.candidate_count == 0
    assert plan.preserved_count == 3


def test_unrecognized_pickle_is_preserved(tmp_path):
    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "custom.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [file],
        deep=True,
    )

    assert plan.candidate_count == 0
    assert plan.preserved_count == 1
    assert file.exists()


def test_known_filename_in_wrong_directory_is_preserved(
    tmp_path,
):
    file = create_file(
        tmp_path,
        "backup/driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [file],
        deep=True,
    )

    assert plan.candidate_count == 0
    assert plan.preserved_count == 1


def test_ownership_marker_is_preserved(tmp_path):
    marker = create_file(
        tmp_path,
        ".f1-rsai-cache-owner",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [marker],
        deep=True,
    )

    assert plan.candidate_count == 0
    assert plan.preserved_count == 1
    assert marker.exists()


def test_duplicate_inventory_is_rejected(tmp_path):
    file = create_file(
        tmp_path,
        HTTP_CACHE_FILENAME,
    )

    with pytest.raises(
        FastF1CleanupError,
        match="Duplicate",
    ):
        build_cleanup_plan(
            tmp_path,
            [file, file],
            deep=True,
        )


def test_external_inventory_is_rejected(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()

    external = create_file(
        tmp_path,
        HTTP_CACHE_FILENAME,
    )

    with pytest.raises(
        FastF1CleanupError,
        match="escapes",
    ):
        build_cleanup_plan(
            cache,
            [external],
            deep=True,
        )


def test_relative_inventory_is_rejected(tmp_path):
    with pytest.raises(
        FastF1CleanupError,
        match="must be absolute",
    ):
        build_cleanup_plan(
            tmp_path,
            [Path(HTTP_CACHE_FILENAME)],
            deep=True,
        )


@pytest.mark.parametrize(
    "value",
    [None, 0, 1, "true", []],
)
def test_invalid_deep_option(tmp_path, value):
    with pytest.raises(
        FastF1CleanupError,
        match="must be boolean",
    ):
        build_cleanup_plan(
            tmp_path,
            [],
            deep=value,
        )


def test_unchanged_candidate_validation(tmp_path):
    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [file],
    )

    validated = validate_cleanup_candidate(
        tmp_path,
        plan.candidates[0],
    )

    assert validated == file
    assert file.exists()


def test_modified_candidate_is_rejected(tmp_path):
    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [file],
    )

    file.write_bytes(b"changed content")

    with pytest.raises(
        FastF1CleanupError,
        match="changed after planning",
    ):
        validate_cleanup_candidate(
            tmp_path,
            plan.candidates[0],
        )


def test_removed_candidate_is_rejected(tmp_path):
    file = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    plan = build_cleanup_plan(
        tmp_path,
        [file],
    )

    file.unlink()

    with pytest.raises(FileNotFoundError):
        validate_cleanup_candidate(
            tmp_path,
            plan.candidates[0],
        )


def test_cleanup_plan_order_is_deterministic(tmp_path):
    first = create_file(
        tmp_path,
        SESSION_DIRECTORY / "weather_data.ff1pkl",
    )

    second = create_file(
        tmp_path,
        SESSION_DIRECTORY / "driver_info.ff1pkl",
    )

    first_plan = build_cleanup_plan(
        tmp_path,
        [first, second],
    )

    second_plan = build_cleanup_plan(
        tmp_path,
        [second, first],
    )

    assert first_plan == second_plan
