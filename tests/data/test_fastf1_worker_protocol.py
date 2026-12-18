import json

import pytest

from f1_rsai.data.fastf1_errors import (
    AcquisitionFailureKind,
)
from f1_rsai.data.fastf1_worker_protocol import (
    MAX_WORKER_REPORT_BYTES,
    SUPPORTED_FAILURE_KINDS,
    WORKER_PROTOCOL_VERSION,
    FastF1WorkerProtocolError,
    WorkerReport,
    WorkerStatus,
    read_worker_report,
    write_worker_report,
)


def test_success_report():
    report = WorkerReport.success()

    assert report.status is WorkerStatus.SUCCESS
    assert report.failure_kind is None
    assert report.version == WORKER_PROTOCOL_VERSION


def test_failure_categories_match_classifier():
    assert SUPPORTED_FAILURE_KINDS == {kind.value for kind in AcquisitionFailureKind}


@pytest.mark.parametrize(
    "kind",
    sorted(SUPPORTED_FAILURE_KINDS),
)
def test_failure_roundtrip(kind):
    original = WorkerReport.failure(kind)

    restored = WorkerReport.from_bytes(original.to_bytes())

    assert restored == original
    assert restored.status is WorkerStatus.FAILURE
    assert restored.failure_kind == kind


def test_success_roundtrip():
    original = WorkerReport.success()

    assert WorkerReport.from_bytes(original.to_bytes()) == original


def test_deterministic_serialization():
    report = WorkerReport.failure("network")

    assert report.to_bytes() == report.to_bytes()


@pytest.mark.parametrize(
    "version",
    [
        0,
        2,
        -1,
        True,
        False,
        "1",
        1.0,
        None,
    ],
)
def test_invalid_protocol_version(version):
    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport(
            status=WorkerStatus.SUCCESS,
            version=version,
        )


@pytest.mark.parametrize(
    "kind",
    [
        "",
        "unsupported",
        None,
        True,
        123,
        [],
        {},
    ],
)
def test_invalid_failure_kind(kind):
    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport.failure(kind)


def test_success_cannot_contain_failure():
    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport(
            status=WorkerStatus.SUCCESS,
            failure_kind="network",
        )


def test_invalid_status():
    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport(status="success")


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{",
        b"null",
        b"[]",
        b"123",
        b'"success"',
        b"\xff",
        b'{"version":NaN}',
        b'{"version":Infinity}',
        b'{"version":-Infinity}',
        b'{"version":1,"version":1}',
    ],
)
def test_malformed_reports(content):
    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport.from_bytes(content)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {
            "version": 1,
            "status": "success",
        },
        {
            "version": 1,
            "status": "success",
            "failure_kind": None,
            "unexpected": True,
        },
        {
            "version": 1,
            "status": "unknown",
            "failure_kind": None,
        },
        {
            "version": 1,
            "status": [],
            "failure_kind": None,
        },
        {
            "version": 1,
            "status": "failure",
            "failure_kind": None,
        },
        {
            "version": 1,
            "status": "success",
            "failure_kind": "network",
        },
    ],
)
def test_invalid_report_structure(payload):
    content = json.dumps(payload).encode("utf-8")

    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport.from_bytes(content)


def test_duplicate_valid_report_field():
    content = b'{"version":1,"status":"success",' b'"status":"failure","failure_kind":null}'

    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport.from_bytes(content)


def test_oversized_report():
    content = b"x" * (MAX_WORKER_REPORT_BYTES + 1)

    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport.from_bytes(content)


def test_invalid_content_type():
    with pytest.raises(FastF1WorkerProtocolError):
        WorkerReport.from_bytes("invalid")


def test_report_contains_only_allowed_fields():
    report = WorkerReport.failure("authentication")

    payload = json.loads(report.to_bytes())

    assert set(payload) == {
        "version",
        "status",
        "failure_kind",
    }


def test_write_and_read_report(tmp_path):
    path = tmp_path / "report.json"

    original = WorkerReport.success()

    write_worker_report(
        path,
        original,
    )

    assert read_worker_report(path) == original


def test_failure_report_file_roundtrip(tmp_path):
    path = tmp_path / "report.json"

    original = WorkerReport.failure("storage")

    write_worker_report(
        path,
        original,
    )

    assert read_worker_report(path) == original


def test_temporary_file_removed(tmp_path):
    path = tmp_path / "report.json"

    write_worker_report(
        path,
        WorkerReport.success(),
    )

    assert list(tmp_path.iterdir()) == [path]


def test_existing_report_not_overwritten(tmp_path):
    path = tmp_path / "report.json"

    original = WorkerReport.success()

    write_worker_report(path, original)

    with pytest.raises(FastF1WorkerProtocolError):
        write_worker_report(
            path,
            WorkerReport.failure("network"),
        )

    assert read_worker_report(path) == original


def test_existing_temporary_file_preserved(tmp_path):
    path = tmp_path / "report.json"
    temporary = tmp_path / ".report.json.tmp"

    temporary.write_bytes(b"existing")

    with pytest.raises(FastF1WorkerProtocolError):
        write_worker_report(
            path,
            WorkerReport.success(),
        )

    assert temporary.read_bytes() == b"existing"
    assert not path.exists()


def test_missing_report(tmp_path):
    with pytest.raises(FastF1WorkerProtocolError):
        read_worker_report(tmp_path / "missing.json")


def test_report_directory_rejected(tmp_path):
    path = tmp_path / "report.json"
    path.mkdir()

    with pytest.raises(FastF1WorkerProtocolError):
        read_worker_report(path)


def test_oversized_report_file(tmp_path):
    path = tmp_path / "report.json"

    path.write_bytes(b"x" * (MAX_WORKER_REPORT_BYTES + 1))

    with pytest.raises(FastF1WorkerProtocolError):
        read_worker_report(path)


def test_invalid_report_file(tmp_path):
    path = tmp_path / "report.json"

    path.write_bytes(b"invalid JSON")

    with pytest.raises(FastF1WorkerProtocolError):
        read_worker_report(path)


def test_missing_parent_directory(tmp_path):
    path = tmp_path / "missing" / "report.json"

    with pytest.raises(FastF1WorkerProtocolError):
        write_worker_report(
            path,
            WorkerReport.success(),
        )

    assert not path.parent.exists()


def test_invalid_report_object(tmp_path):
    path = tmp_path / "report.json"

    with pytest.raises(FastF1WorkerProtocolError):
        write_worker_report(path, {})

    assert not path.exists()
