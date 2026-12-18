import pytest

from f1_rsai.data.fastf1_lifecycle import (
    LIFECYCLE_FAILURE_ATTRIBUTE,
    LifecycleFailureKind,
    collect_lifecycle_failures,
    copy_lifecycle_failures,
    get_lifecycle_failures,
    has_lifecycle_failure,
    record_lifecycle_failure,
)

SAFE_NOTE = "Resource cleanup failed."


def test_no_lifecycle_failure():
    error = RuntimeError("Acquisition failed")

    assert get_lifecycle_failures(error) == ()
    assert collect_lifecycle_failures(error) == ()
    assert not has_lifecycle_failure(error)


@pytest.mark.parametrize(
    "kind",
    list(LifecycleFailureKind),
)
def test_record_lifecycle_failure(kind):
    error = RuntimeError("Acquisition failed")

    record_lifecycle_failure(
        error,
        kind,
        SAFE_NOTE,
    )

    assert get_lifecycle_failures(error) == (kind,)
    assert collect_lifecycle_failures(error) == (kind,)
    assert has_lifecycle_failure(error)
    assert error.__notes__ == [SAFE_NOTE]


def test_duplicate_failure_not_recorded_twice():
    error = RuntimeError()

    for _ in range(3):
        record_lifecycle_failure(
            error,
            LifecycleFailureKind.AUTHENTICATION_RESET,
            SAFE_NOTE,
        )

    assert get_lifecycle_failures(error) == (LifecycleFailureKind.AUTHENTICATION_RESET,)

    assert error.__notes__ == [SAFE_NOTE]


def test_multiple_failure_categories():
    error = RuntimeError()

    for kind in LifecycleFailureKind:
        record_lifecycle_failure(
            error,
            kind,
            SAFE_NOTE,
        )

    assert get_lifecycle_failures(error) == tuple(LifecycleFailureKind)


def test_collect_from_explicit_cause():
    original = RuntimeError()

    record_lifecycle_failure(
        original,
        LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,
        SAFE_NOTE,
    )

    wrapper = RuntimeError()
    wrapper.__cause__ = original

    assert collect_lifecycle_failures(wrapper) == (LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,)

    assert has_lifecycle_failure(wrapper)


def test_collect_multiple_exception_levels():
    first = RuntimeError()
    second = RuntimeError()
    third = RuntimeError()

    first.__cause__ = second
    second.__cause__ = third

    record_lifecycle_failure(
        first,
        LifecycleFailureKind.AUTHENTICATION_RESET,
        SAFE_NOTE,
    )

    record_lifecycle_failure(
        third,
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        SAFE_NOTE,
    )

    assert collect_lifecycle_failures(first) == (
        LifecycleFailureKind.AUTHENTICATION_RESET,
        LifecycleFailureKind.FILE_LOCK_RELEASE,
    )


def test_duplicate_categories_across_causes():
    first = RuntimeError()
    second = RuntimeError()

    first.__cause__ = second

    for error in (first, second):
        record_lifecycle_failure(
            error,
            LifecycleFailureKind.PROVIDER_STATE_RESTORE,
            SAFE_NOTE,
        )

    assert collect_lifecycle_failures(first) == (LifecycleFailureKind.PROVIDER_STATE_RESTORE,)


def test_exception_cause_cycle():
    first = RuntimeError()
    second = RuntimeError()

    first.__cause__ = second
    second.__cause__ = first

    record_lifecycle_failure(
        second,
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        SAFE_NOTE,
    )

    assert collect_lifecycle_failures(first) == (LifecycleFailureKind.FILE_LOCK_RELEASE,)


def test_implicit_context_is_not_collected():
    original = RuntimeError()
    wrapper = RuntimeError()

    wrapper.__context__ = original

    record_lifecycle_failure(
        original,
        LifecycleFailureKind.AUTHENTICATION_RESET,
        SAFE_NOTE,
    )

    assert not has_lifecycle_failure(wrapper)


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        True,
        123,
        "authentication_reset",
        [],
        {},
    ],
)
def test_invalid_failure_metadata(invalid_value):
    error = RuntimeError()

    setattr(
        error,
        LIFECYCLE_FAILURE_ATTRIBUTE,
        invalid_value,
    )

    assert get_lifecycle_failures(error) == ()


def test_invalid_tuple_entries_are_ignored():
    error = RuntimeError()

    setattr(
        error,
        LIFECYCLE_FAILURE_ATTRIBUTE,
        (
            "invalid",
            LifecycleFailureKind.FILE_LOCK_RELEASE,
            None,
        ),
    )

    assert get_lifecycle_failures(error) == (LifecycleFailureKind.FILE_LOCK_RELEASE,)


def test_copy_lifecycle_failures():
    source = RuntimeError()
    target = RuntimeError()

    record_lifecycle_failure(
        source,
        LifecycleFailureKind.AUTHENTICATION_RESET,
        SAFE_NOTE,
    )

    copy_lifecycle_failures(source, target)

    assert get_lifecycle_failures(target) == (LifecycleFailureKind.AUTHENTICATION_RESET,)


def test_copy_preserves_existing_failures():
    source = RuntimeError()
    target = RuntimeError()

    record_lifecycle_failure(
        source,
        LifecycleFailureKind.AUTHENTICATION_RESET,
        SAFE_NOTE,
    )

    record_lifecycle_failure(
        target,
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        SAFE_NOTE,
    )

    copy_lifecycle_failures(source, target)

    assert get_lifecycle_failures(target) == (
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        LifecycleFailureKind.AUTHENTICATION_RESET,
    )


def test_copy_deduplicates_failures():
    source = RuntimeError()
    target = RuntimeError()

    for error in (source, target):
        record_lifecycle_failure(
            error,
            LifecycleFailureKind.AUTHENTICATION_RESET,
            SAFE_NOTE,
        )

    copy_lifecycle_failures(source, target)

    assert get_lifecycle_failures(target) == (LifecycleFailureKind.AUTHENTICATION_RESET,)


def test_copy_collects_nested_failures():
    source = RuntimeError()
    original = RuntimeError()
    target = RuntimeError()

    source.__cause__ = original

    record_lifecycle_failure(
        original,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        SAFE_NOTE,
    )

    copy_lifecycle_failures(source, target)

    assert get_lifecycle_failures(target) == (LifecycleFailureKind.PROVIDER_STATE_RESTORE,)


def test_copy_without_failures():
    source = RuntimeError()
    target = RuntimeError()

    copy_lifecycle_failures(source, target)

    assert not has_lifecycle_failure(target)


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_primary_exception_identity_preserved(error_type):
    error = error_type("Original failure")

    record_lifecycle_failure(
        error,
        LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,
        SAFE_NOTE,
    )

    with pytest.raises(error_type) as exc_info:
        raise error

    assert exc_info.value is error
    assert has_lifecycle_failure(error)


def test_diagnostics_do_not_copy_sensitive_exception_message():
    source = RuntimeError("sensitive-provider-value")
    target = RuntimeError("Acquisition failed")

    record_lifecycle_failure(
        source,
        LifecycleFailureKind.AUTHENTICATION_RESET,
        SAFE_NOTE,
    )

    copy_lifecycle_failures(source, target)

    assert "sensitive-provider-value" not in str(target)

    assert get_lifecycle_failures(target) == (LifecycleFailureKind.AUTHENTICATION_RESET,)
