from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import joblib
from filelock import FileLock

from f1_rsai.modeling.advanced_pace_artifact_contract import (
    MAX_ARTIFACT_MANIFEST_BYTES,
    MAX_ARTIFACT_MODEL_BYTES,
    MAX_ARTIFACT_REPORT_BYTES,
    AdvancedPaceArtifactConflict,
    AdvancedPaceArtifactError,
    AdvancedPaceArtifactEvidence,
    AdvancedPaceArtifactFile,
    AdvancedPaceArtifactManifest,
    AdvancedPaceArtifactNotFound,
    artifact_sha256,
    canonical_artifact_json,
    validate_digest,
)
from f1_rsai.modeling.advanced_pace_experiment import (
    AdvancedPaceExperiment,
    current_runtime_versions,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)


def _assert_safe_path(path: Path) -> None:
    for component in (
        path,
        *path.parents,
    ):
        if component.is_symlink():
            raise AdvancedPaceArtifactError(f"Symbolic link is not permitted: {component}")

        if component.exists():
            attributes = getattr(
                component.lstat(),
                "st_file_attributes",
                0,
            )

            if attributes & 0x400:
                raise AdvancedPaceArtifactError(f"Reparse point is not permitted: {component}")


def _read_limited(
    path: Path,
    maximum: int,
) -> bytes:
    _assert_safe_path(path)

    if not path.is_file():
        raise AdvancedPaceArtifactError(f"Artifact file is missing: {path.name}")

    stat = path.stat()

    if stat.st_nlink != 1:
        raise AdvancedPaceArtifactError("Hard-linked artifact file is not permitted.")

    if not 0 < stat.st_size <= maximum:
        raise AdvancedPaceArtifactError("Invalid artifact file size.")

    with path.open("rb") as handle:
        data = handle.read(maximum + 1)

    if not 0 < len(data) <= maximum:
        raise AdvancedPaceArtifactError("Artifact read exceeds size limit.")

    return data


def _write_file(
    path: Path,
    data: bytes,
) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _unique_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}

    for key, value in pairs:
        if key in result:
            raise AdvancedPaceArtifactError("Duplicate JSON key.")

        result[key] = value

    return result


def _reject_constant(value: str) -> object:
    raise AdvancedPaceArtifactError(f"Invalid JSON constant: {value}")


def _decode_json(
    data: bytes,
) -> dict[str, object]:
    try:
        payload: object = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        raise AdvancedPaceArtifactError("Invalid artifact JSON.") from exc

    if not isinstance(payload, dict):
        raise AdvancedPaceArtifactError("Artifact JSON must be an object.")

    result = cast(
        dict[str, object],
        payload,
    )

    if canonical_artifact_json(result) != data:
        raise AdvancedPaceArtifactError("Noncanonical artifact JSON.")

    return result


def _decode_manifest(
    data: bytes,
) -> AdvancedPaceArtifactManifest:
    payload = _decode_json(data)

    try:
        runtime = cast(
            dict[str, str],
            payload["runtime_versions"],
        )

        files = cast(
            list[dict[str, object]],
            payload["files"],
        )

        manifest = AdvancedPaceArtifactManifest(
            experiment_fingerprint=cast(
                str,
                payload["experiment_fingerprint"],
            ),
            evaluation_fingerprint=cast(
                str,
                payload["evaluation_fingerprint"],
            ),
            diagnostics_fingerprint=cast(
                str,
                payload["diagnostics_fingerprint"],
            ),
            source_dataset_fingerprint=cast(
                str,
                payload["source_dataset_fingerprint"],
            ),
            split_fingerprint=cast(
                str,
                payload["split_fingerprint"],
            ),
            champion_kind=cast(
                str,
                payload["champion_kind"],
            ),
            champion_configuration_fingerprint=cast(
                str,
                payload["champion_configuration_fingerprint"],
            ),
            evidence=AdvancedPaceArtifactEvidence(cast(str, payload["evidence"])),
            runtime_versions=tuple((name, runtime[name]) for name, _ in current_runtime_versions()),
            files=tuple(
                AdvancedPaceArtifactFile(
                    name=cast(str, item["name"]),
                    sha256=cast(str, item["sha256"]),
                    size_bytes=cast(
                        int,
                        item["size_bytes"],
                    ),
                )
                for item in files
            ),
        )
    except (
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise AdvancedPaceArtifactError("Invalid artifact manifest.") from exc

    if canonical_artifact_json(manifest.payload()) != data:
        raise AdvancedPaceArtifactError("Artifact manifest schema mismatch.")

    return manifest


@dataclass(frozen=True, slots=True)
class AdvancedPaceStoredArtifact:
    directory: Path

    manifest: AdvancedPaceArtifactManifest

    report: dict[str, object]


class AdvancedPaceArtifactStore:
    def __init__(
        self,
        directory: Path | str,
    ) -> None:
        self.directory = Path(os.path.abspath(directory))

        self.lock_path = self.directory / ".advanced-pace-artifacts.lock"

    def path_for(
        self,
        fingerprint: str,
    ) -> Path:
        validate_digest(fingerprint)

        return self.directory / fingerprint

    def _prepare_directory(self) -> None:
        _assert_safe_path(self.directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        _assert_safe_path(self.directory)
        _assert_safe_path(self.lock_path)

    def _verify_directory(
        self,
        directory: Path,
        fingerprint: str,
    ) -> tuple[
        AdvancedPaceStoredArtifact,
        bytes,
    ]:
        _assert_safe_path(directory)

        if not directory.exists():
            raise AdvancedPaceArtifactNotFound("Experiment artifact does not exist.")

        if not directory.is_dir():
            raise AdvancedPaceArtifactError("Artifact location is not a directory.")

        names = {item.name for item in directory.iterdir()}

        if names != {
            "manifest.json",
            "report.json",
            "champion.joblib",
        }:
            raise AdvancedPaceArtifactError("Unexpected artifact directory inventory.")

        manifest = _decode_manifest(
            _read_limited(
                directory / "manifest.json",
                MAX_ARTIFACT_MANIFEST_BYTES,
            )
        )

        if manifest.experiment_fingerprint != fingerprint:
            raise AdvancedPaceArtifactError("Artifact experiment fingerprint mismatch.")

        report_bytes = _read_limited(
            directory / "report.json",
            MAX_ARTIFACT_REPORT_BYTES,
        )

        model_bytes = _read_limited(
            directory / "champion.joblib",
            MAX_ARTIFACT_MODEL_BYTES,
        )

        contents = {
            "report.json": report_bytes,
            "champion.joblib": model_bytes,
        }

        for entry in manifest.files:
            data = contents[entry.name]

            if len(data) != entry.size_bytes or artifact_sha256(data) != entry.sha256:
                raise AdvancedPaceArtifactError(f"Artifact integrity failure: {entry.name}")

        if artifact_sha256(report_bytes) != fingerprint:
            raise AdvancedPaceArtifactError("Experiment report fingerprint mismatch.")

        report = _decode_json(report_bytes)

        expected = {
            "evaluation_fingerprint": (manifest.evaluation_fingerprint),
            "diagnostics_fingerprint": (manifest.diagnostics_fingerprint),
            "source_dataset_fingerprint": (manifest.source_dataset_fingerprint),
            "split_fingerprint": (manifest.split_fingerprint),
            "evidence": manifest.evidence.value,
            "runtime_versions": dict(manifest.runtime_versions),
            "deployment_authorized": False,
        }

        for key, value in expected.items():
            if report.get(key) != value:
                raise AdvancedPaceArtifactError(f"Artifact report mismatch: {key}")

        return (
            AdvancedPaceStoredArtifact(
                directory=directory,
                manifest=manifest,
                report=report,
            ),
            model_bytes,
        )

    def load(
        self,
        fingerprint: str,
    ) -> AdvancedPaceStoredArtifact:
        stored, _ = self._verify_directory(
            self.path_for(fingerprint),
            fingerprint,
        )

        return stored

    def save(
        self,
        experiment: AdvancedPaceExperiment,
    ) -> AdvancedPaceStoredArtifact:
        self._prepare_directory()

        report_bytes = canonical_artifact_json(experiment.payload())

        fingerprint = artifact_sha256(report_bytes)

        destination = self.path_for(fingerprint)

        with FileLock(
            str(self.lock_path),
            timeout=60,
        ):
            _assert_safe_path(destination)

            if destination.exists():
                return self.load(fingerprint)

            buffer = io.BytesIO()

            joblib.dump(
                experiment.champion_model,
                buffer,
                compress=3,
            )

            model_bytes = buffer.getvalue()

            manifest = AdvancedPaceArtifactManifest(
                experiment_fingerprint=fingerprint,
                evaluation_fingerprint=(experiment.evaluation.fingerprint),
                diagnostics_fingerprint=(experiment.diagnostics.fingerprint),
                source_dataset_fingerprint=(experiment.source_dataset_fingerprint),
                split_fingerprint=(experiment.split.fingerprint),
                champion_kind=(experiment.champion_model.config.kind.value),
                champion_configuration_fingerprint=(experiment.champion_model.config.fingerprint),
                evidence=experiment.evidence,
                runtime_versions=current_runtime_versions(),
                files=(
                    AdvancedPaceArtifactFile(
                        name="report.json",
                        sha256=artifact_sha256(report_bytes),
                        size_bytes=len(report_bytes),
                    ),
                    AdvancedPaceArtifactFile(
                        name="champion.joblib",
                        sha256=artifact_sha256(model_bytes),
                        size_bytes=len(model_bytes),
                    ),
                ),
            )

            stage = Path(
                tempfile.mkdtemp(
                    prefix=".artifact-stage-",
                    dir=self.directory,
                )
            )

            try:
                _write_file(
                    stage / "report.json",
                    report_bytes,
                )

                _write_file(
                    stage / "champion.joblib",
                    model_bytes,
                )

                _write_file(
                    stage / "manifest.json",
                    canonical_artifact_json(manifest.payload()),
                )

                self._verify_directory(
                    stage,
                    fingerprint,
                )

                if destination.exists():
                    raise AdvancedPaceArtifactConflict("Artifact destination already exists.")

                stage.rename(destination)

            finally:
                if stage.exists():
                    shutil.rmtree(stage)

            return self.load(fingerprint)

    def load_trusted_model(
        self,
        fingerprint: str,
        *,
        trusted: bool = False,
        expected_manifest_fingerprint: str,
    ) -> AdvancedPaceModel:
        if trusted is not True:
            raise AdvancedPaceArtifactError("Explicit trusted model loading is required.")

        validate_digest(expected_manifest_fingerprint)

        stored, model_bytes = self._verify_directory(
            self.path_for(fingerprint),
            fingerprint,
        )

        manifest = stored.manifest

        if manifest.fingerprint != expected_manifest_fingerprint:
            raise AdvancedPaceArtifactError("Trusted manifest fingerprint mismatch.")

        if manifest.runtime_versions != current_runtime_versions():
            raise AdvancedPaceArtifactError("Model runtime version mismatch.")

        model: object = joblib.load(io.BytesIO(model_bytes))

        if not isinstance(
            model,
            AdvancedPaceModel,
        ):
            raise AdvancedPaceArtifactError("Unexpected serialized model type.")

        if not model.fitted:
            raise AdvancedPaceArtifactError("Serialized model is not fitted.")

        if (
            model.config.kind.value != manifest.champion_kind
            or model.config.fingerprint != manifest.champion_configuration_fingerprint
        ):
            raise AdvancedPaceArtifactError("Serialized model configuration mismatch.")

        if model.fit_summary.source_dataset_fingerprint != manifest.source_dataset_fingerprint:
            raise AdvancedPaceArtifactError("Serialized model source mismatch.")

        if model.fit_summary.payload() != stored.report.get("champion_fit_summary"):
            raise AdvancedPaceArtifactError("Serialized model fit provenance mismatch.")

        return model
