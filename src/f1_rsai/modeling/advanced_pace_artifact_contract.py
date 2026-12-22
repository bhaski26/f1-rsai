from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import StrEnum

ADVANCED_PACE_ARTIFACT_VERSION = 1

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

MAX_ARTIFACT_MANIFEST_BYTES = 1024 * 1024

MAX_ARTIFACT_REPORT_BYTES = 64 * 1024 * 1024

MAX_ARTIFACT_MODEL_BYTES = 512 * 1024 * 1024


class AdvancedPaceArtifactError(RuntimeError):
    pass


class AdvancedPaceArtifactNotFound(AdvancedPaceArtifactError):
    pass


class AdvancedPaceArtifactConflict(AdvancedPaceArtifactError):
    pass


class AdvancedPaceArtifactEvidence(StrEnum):
    SYNTHETIC = "synthetic"
    HISTORICAL_UNVERIFIED = "historical_unverified"


def validate_digest(value: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise AdvancedPaceArtifactError("Invalid SHA-256 digest.")


def canonical_artifact_json(
    payload: dict[str, object],
) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def artifact_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class AdvancedPaceArtifactFile:
    name: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if self.name not in (
            "report.json",
            "champion.joblib",
        ):
            raise AdvancedPaceArtifactError("Unsupported artifact filename.")

        validate_digest(self.sha256)

        if type(self.size_bytes) is not int or self.size_bytes < 1:
            raise AdvancedPaceArtifactError("Invalid artifact file size.")

        maximum = (
            MAX_ARTIFACT_REPORT_BYTES if self.name == "report.json" else MAX_ARTIFACT_MODEL_BYTES
        )

        if self.size_bytes > maximum:
            raise AdvancedPaceArtifactError("Artifact file exceeds size limit.")

    def payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvancedPaceArtifactManifest:
    experiment_fingerprint: str

    evaluation_fingerprint: str
    diagnostics_fingerprint: str

    source_dataset_fingerprint: str
    split_fingerprint: str

    champion_kind: str
    champion_configuration_fingerprint: str

    evidence: AdvancedPaceArtifactEvidence

    runtime_versions: tuple[tuple[str, str], ...]

    files: tuple[AdvancedPaceArtifactFile, ...]

    def __post_init__(self) -> None:
        for digest in (
            self.experiment_fingerprint,
            self.evaluation_fingerprint,
            self.diagnostics_fingerprint,
            self.source_dataset_fingerprint,
            self.split_fingerprint,
            self.champion_configuration_fingerprint,
        ):
            validate_digest(digest)

        if not isinstance(
            self.evidence,
            AdvancedPaceArtifactEvidence,
        ):
            raise AdvancedPaceArtifactError("Invalid artifact evidence.")

        if self.champion_kind not in (
            "last_lap",
            "rolling_median",
            "ridge",
            "random_forest",
            "extra_trees",
            "hist_gradient_boosting",
        ):
            raise AdvancedPaceArtifactError("Invalid artifact champion kind.")

        names = tuple(item.name for item in self.files)

        if names != (
            "report.json",
            "champion.joblib",
        ):
            raise AdvancedPaceArtifactError("Invalid artifact file inventory.")

        runtime_names = tuple(name for name, _ in self.runtime_versions)

        if runtime_names != (
            "python",
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "joblib",
            "pydantic",
        ):
            raise AdvancedPaceArtifactError("Invalid runtime version inventory.")

        if any(not isinstance(version, str) or not version for _, version in self.runtime_versions):
            raise AdvancedPaceArtifactError("Invalid runtime version.")

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": (ADVANCED_PACE_ARTIFACT_VERSION),
            "experiment_fingerprint": (self.experiment_fingerprint),
            "evaluation_fingerprint": (self.evaluation_fingerprint),
            "diagnostics_fingerprint": (self.diagnostics_fingerprint),
            "source_dataset_fingerprint": (self.source_dataset_fingerprint),
            "split_fingerprint": (self.split_fingerprint),
            "champion_kind": self.champion_kind,
            "champion_configuration_fingerprint": (self.champion_configuration_fingerprint),
            "evidence": self.evidence.value,
            "runtime_versions": dict(self.runtime_versions),
            "files": [item.payload() for item in self.files],
            "deployment_authorized": False,
        }

    @property
    def fingerprint(self) -> str:
        return artifact_sha256(canonical_artifact_json(self.payload()))
