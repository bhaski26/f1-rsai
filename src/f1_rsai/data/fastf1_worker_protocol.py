from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    protected_cleanup,
)
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
)

WORKER_PROTOCOL_VERSION = 1
MAX_WORKER_REPORT_BYTES = 4096
WORKER_REPORT_FILENAME = "worker_report.json"

SUPPORTED_FAILURE_KINDS = frozenset(
    {
        "configuration",
        "authentication",
        "rate_limit",
        "network",
        "timeout",
        "invalid_request",
        "missing_data",
        "invalid_data",
        "storage",
        "lock_timeout",
        "provider",
        "unknown",
    }
)


class FastF1WorkerProtocolError(RuntimeError):
    """Raised when a worker diagnostic report is invalid."""


class WorkerStatus(StrEnum):
    """Supported worker completion states."""

    SUCCESS = "success"
    FAILURE = "failure"


@dataclass(frozen=True, slots=True)
class WorkerReport:
    """Immutable, validated worker completion report."""

    status: WorkerStatus
    failure_kind: str | None = None
    version: int = WORKER_PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != WORKER_PROTOCOL_VERSION:
            raise FastF1WorkerProtocolError("Unsupported worker protocol version.")

        if not isinstance(self.status, WorkerStatus):
            raise FastF1WorkerProtocolError("Invalid worker status.")

        if self.status is WorkerStatus.SUCCESS:
            if self.failure_kind is not None:
                raise FastF1WorkerProtocolError(
                    "Successful worker report cannot contain a failure."
                )

            return

        if type(self.failure_kind) is not str or self.failure_kind not in SUPPORTED_FAILURE_KINDS:
            raise FastF1WorkerProtocolError("Invalid worker failure classification.")

    @classmethod
    def success(cls) -> WorkerReport:
        return cls(status=WorkerStatus.SUCCESS)

    @classmethod
    def failure(cls, kind: str) -> WorkerReport:
        return cls(
            status=WorkerStatus.FAILURE,
            failure_kind=kind,
        )

    def to_bytes(self) -> bytes:
        """Serialize the report without sensitive diagnostic text."""

        payload = {
            "version": self.version,
            "status": self.status.value,
            "failure_kind": self.failure_kind,
        }

        return json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, content: bytes) -> WorkerReport:
        """Decode and validate an untrusted worker report."""

        if type(content) is not bytes:
            raise FastF1WorkerProtocolError("Worker report must contain bytes.")

        if not content or len(content) > MAX_WORKER_REPORT_BYTES:
            raise FastF1WorkerProtocolError("Worker report exceeds supported size bounds.")

        try:
            payload = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )

        except (
            UnicodeError,
            ValueError,
            RecursionError,
        ) as exc:
            raise FastF1WorkerProtocolError("Worker report is not valid JSON.") from exc

        if type(payload) is not dict:
            raise FastF1WorkerProtocolError("Worker report must contain a JSON object.")

        if set(payload) != {
            "version",
            "status",
            "failure_kind",
        }:
            raise FastF1WorkerProtocolError("Unexpected worker report fields.")

        if type(payload["status"]) is not str:
            raise FastF1WorkerProtocolError("Invalid worker status.")

        try:
            status = WorkerStatus(payload["status"])

        except ValueError as exc:
            raise FastF1WorkerProtocolError("Unsupported worker status.") from exc

        return cls(
            version=payload["version"],
            status=status,
            failure_kind=payload["failure_kind"],
        )


def _unique_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    """Reject duplicate JSON object keys."""

    result: dict[str, object] = {}

    for key, value in pairs:
        if key in result:
            raise FastF1WorkerProtocolError("Duplicate worker report field.")

        result[key] = value

    return result


def _reject_constant(value: str) -> None:
    """Reject nonstandard JSON numeric constants."""

    raise FastF1WorkerProtocolError("Invalid worker report numeric constant.")


def write_worker_report(
    path: Path,
    report: WorkerReport,
) -> None:
    """Publish a report while preserving primary failures."""

    if not isinstance(report, WorkerReport):
        raise FastF1WorkerProtocolError("Invalid worker report object.")

    temporary = path.with_name(f".{path.name}.tmp")
    created = False

    def cleanup() -> None:
        if created:
            temporary.unlink(missing_ok=True)

    try:
        with protected_cleanup(
            cleanup,
            kind=LifecycleFailureKind.WORKER_REPORT_CLEANUP,
            note="Unable to remove temporary worker report.",
        ):
            ensure_safe_ancestry(path)
            ensure_safe_ancestry(temporary)

            if path.exists():
                raise FastF1WorkerProtocolError("Worker report already exists.")

            with temporary.open("xb") as stream:
                created = True
                stream.write(report.to_bytes())
                stream.flush()

            ensure_regular_file(temporary)
            temporary.replace(path)
            created = False

    except FastF1WorkerProtocolError:
        raise

    except Exception as exc:
        raise FastF1WorkerProtocolError("Unable to publish worker report.") from exc


def read_worker_report(path: Path) -> WorkerReport:
    """Read a bounded report from safe local storage."""

    try:
        ensure_safe_ancestry(path)
        ensure_regular_file(path)

        with path.open("rb") as stream:
            content = stream.read(MAX_WORKER_REPORT_BYTES + 1)

    except Exception as exc:
        raise FastF1WorkerProtocolError("Unable to read worker report.") from exc

    return WorkerReport.from_bytes(content)
