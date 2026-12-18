from unittest.mock import Mock

import pytest

from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    collect_lifecycle_failures,
    protected_cleanup,
    record_lifecycle_failure,
)

SAFE_NOTE = "Resource cleanup failed."


@pytest.mark.parametrize("kind", list(LifecycleFailureKind))
def test_cleanup_after_success(kind):
    cleanup = Mock()

    with protected_cleanup(
        cleanup,
        kind=kind,
        note=SAFE_NOTE,
    ):
        cleanup.assert_not_called()

    cleanup.assert_called_once_with()


@pytest.mark.parametrize("kind", list(LifecycleFailureKind))
def test_cleanup_after_primary_failure(kind):
    cleanup = Mock()
    original = RuntimeError("Primary failure")

    with (
        pytest.raises(RuntimeError) as exc_info,
        protected_cleanup(
            cleanup,
            kind=kind,
            note=SAFE_NOTE,
        ),
    ):
        raise original

    assert exc_info.value is original
    assert collect_lifecycle_failures(original) == ()

    cleanup.assert_called_once_with()


@pytest.mark.parametrize("kind", list(LifecycleFailureKind))
@pytest.mark.parametrize(
    "error_type",
    [RuntimeError, KeyboardInterrupt, SystemExit],
)
def test_cleanup_failure_after_success(kind, error_type):
    original = error_type("Cleanup failed")
    cleanup = Mock(side_effect=original)

    with (
        pytest.raises(error_type) as exc_info,
        protected_cleanup(
            cleanup,
            kind=kind,
            note=SAFE_NOTE,
        ),
    ):
        pass

    assert exc_info.value is original
    assert collect_lifecycle_failures(original) == (kind,)
    assert SAFE_NOTE in original.__notes__

    cleanup.assert_called_once_with()


@pytest.mark.parametrize("kind", list(LifecycleFailureKind))
@pytest.mark.parametrize(
    "primary_type",
    [RuntimeError, KeyboardInterrupt, SystemExit],
)
@pytest.mark.parametrize(
    "cleanup_type",
    [RuntimeError, KeyboardInterrupt, SystemExit],
)
def test_cleanup_preserves_primary_failure(
    kind,
    primary_type,
    cleanup_type,
):
    original = primary_type("Primary failure")

    cleanup = Mock(side_effect=cleanup_type("Secondary failure"))

    with (
        pytest.raises(primary_type) as exc_info,
        protected_cleanup(
            cleanup,
            kind=kind,
            note=SAFE_NOTE,
        ),
    ):
        raise original

    assert exc_info.value is original
    assert collect_lifecycle_failures(original) == (kind,)
    assert SAFE_NOTE in original.__notes__

    cleanup.assert_called_once_with()


def test_nested_cleanup_order():
    calls = []

    def release_outer():
        calls.append("outer")

    def release_inner():
        calls.append("inner")

    with (
        protected_cleanup(
            release_outer,
            kind=LifecycleFailureKind.THREAD_LOCK_RELEASE,
            note=SAFE_NOTE,
        ),
        protected_cleanup(
            release_inner,
            kind=LifecycleFailureKind.FILE_LOCK_RELEASE,
            note=SAFE_NOTE,
        ),
    ):
        calls.append("body")

    assert calls == [
        "body",
        "inner",
        "outer",
    ]


def test_nested_cleanup_failures_preserve_primary():
    original = ValueError("Acquisition failed")

    outer = Mock(side_effect=RuntimeError("Outer cleanup failed"))

    inner = Mock(side_effect=RuntimeError("Inner cleanup failed"))

    with (
        pytest.raises(ValueError) as exc_info,
        protected_cleanup(
            outer,
            kind=LifecycleFailureKind.THREAD_LOCK_RELEASE,
            note=SAFE_NOTE,
        ),
        protected_cleanup(
            inner,
            kind=LifecycleFailureKind.FILE_LOCK_RELEASE,
            note=SAFE_NOTE,
        ),
    ):
        raise original

    assert exc_info.value is original

    assert collect_lifecycle_failures(original) == (
        LifecycleFailureKind.FILE_LOCK_RELEASE,
        LifecycleFailureKind.THREAD_LOCK_RELEASE,
    )

    outer.assert_called_once_with()
    inner.assert_called_once_with()


def test_outer_cleanup_runs_after_inner_failure():
    original = RuntimeError("Inner cleanup failed")

    outer = Mock()
    inner = Mock(side_effect=original)

    with (
        pytest.raises(RuntimeError) as exc_info,
        protected_cleanup(
            outer,
            kind=LifecycleFailureKind.THREAD_LOCK_RELEASE,
            note=SAFE_NOTE,
        ),
        protected_cleanup(
            inner,
            kind=LifecycleFailureKind.FILE_LOCK_RELEASE,
            note=SAFE_NOTE,
        ),
    ):
        pass

    assert exc_info.value is original

    assert collect_lifecycle_failures(original) == (LifecycleFailureKind.FILE_LOCK_RELEASE,)

    outer.assert_called_once_with()
    inner.assert_called_once_with()


def test_existing_lifecycle_metadata_preserved():
    original = RuntimeError("Primary failure")

    record_lifecycle_failure(
        original,
        LifecycleFailureKind.AUTHENTICATION_RESET,
        SAFE_NOTE,
    )

    cleanup = Mock(side_effect=RuntimeError("Cleanup failed"))

    with (
        pytest.raises(RuntimeError),
        protected_cleanup(
            cleanup,
            kind=LifecycleFailureKind.FILE_LOCK_RELEASE,
            note=SAFE_NOTE,
        ),
    ):
        raise original

    assert collect_lifecycle_failures(original) == (
        LifecycleFailureKind.AUTHENTICATION_RESET,
        LifecycleFailureKind.FILE_LOCK_RELEASE,
    )


def test_secondary_lifecycle_metadata_propagated():
    original = RuntimeError("Primary failure")
    secondary = RuntimeError("Cleanup failed")

    record_lifecycle_failure(
        secondary,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
        SAFE_NOTE,
    )

    cleanup = Mock(side_effect=secondary)

    with (
        pytest.raises(RuntimeError),
        protected_cleanup(
            cleanup,
            kind=LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,
            note=SAFE_NOTE,
        ),
    ):
        raise original

    assert collect_lifecycle_failures(original) == (
        LifecycleFailureKind.PROVIDER_RESOURCE_CLEANUP,
        LifecycleFailureKind.PROVIDER_STATE_RESTORE,
    )


def test_sensitive_cleanup_message_not_copied():
    original = RuntimeError("Acquisition failed")

    cleanup = Mock(side_effect=RuntimeError("sensitive-provider-value"))

    with (
        pytest.raises(RuntimeError),
        protected_cleanup(
            cleanup,
            kind=LifecycleFailureKind.AUTHENTICATION_RESET,
            note=SAFE_NOTE,
        ),
    ):
        raise original

    assert "sensitive-provider-value" not in str(original)

    assert "sensitive-provider-value" not in " ".join(original.__notes__)
