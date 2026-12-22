"""Content-addressed JSON storage for hierarchical tyre artifacts."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    validate_digest,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreHierarchyEffect,
    TyreHierarchyLevel,
    TyreHierarchyStatus,
)
from f1_rsai.modeling.tyre_hierarchy_artifact import (
    TYRE_HIERARCHY_ARTIFACT_VERSION,
    TyreHierarchyArtifact,
    TyreHierarchyCurve,
)

MAXIMUM_ARTIFACT_BYTES = 32 * 1024 * 1024


class TyreHierarchyArtifactStoreError(TyreDegradationError):
    """Invalid or inaccessible hierarchy artifact."""


def encode_hierarchy_artifact(
    artifact: TyreHierarchyArtifact,
) -> bytes:
    return json.dumps(
        artifact.payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise TyreHierarchyArtifactStoreError(f"Duplicate JSON key: {key}.")

        result[key] = value

    return result


def reject_nonfinite(value: str) -> Any:
    raise TyreHierarchyArtifactStoreError(f"Nonfinite JSON constant: {value}.")


def decode_curve(
    payload: dict[str, Any],
) -> TyreDegradationCurve:
    return TyreDegradationCurve(
        kind=TyreDegradationModelKind(payload["kind"]),
        linear_rate_seconds_per_lap=(payload["linear_rate_seconds_per_lap"]),
        quadratic_rate_seconds_per_lap_squared=(payload["quadratic_rate_seconds_per_lap_squared"]),
        exponential_scale_seconds=(payload["exponential_scale_seconds"]),
        exponential_growth_per_lap=(payload["exponential_growth_per_lap"]),
        cliff_age_laps=payload["cliff_age_laps"],
        cliff_rate_seconds_per_lap=(payload["cliff_rate_seconds_per_lap"]),
    )


def decode_effect(
    payload: dict[str, Any],
) -> TyreHierarchyEffect:
    return TyreHierarchyEffect(
        level=TyreHierarchyLevel(payload["level"]),
        compound=TyreDegradationCompound(payload["compound"]),
        group_id=payload["group_id"],
        status=TyreHierarchyStatus(payload["status"]),
        training_races=payload["training_races"],
        training_stints=payload["training_stints"],
        training_observations=(payload["training_observations"]),
        adjustment_seconds_per_lap=(payload["adjustment_seconds_per_lap"]),
    )


def decode_hierarchy_artifact(
    encoded: bytes,
) -> TyreHierarchyArtifact:
    if len(encoded) > MAXIMUM_ARTIFACT_BYTES:
        raise TyreHierarchyArtifactStoreError("Hierarchy artifact exceeds size limit.")

    try:
        payload = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_nonfinite,
        )

        if not isinstance(payload, dict):
            raise TyreHierarchyArtifactStoreError("Artifact root must be an object.")

        if (
            type(payload["schema_version"]) is not int
            or payload["schema_version"] != TYRE_HIERARCHY_ARTIFACT_VERSION
        ):
            raise TyreHierarchyArtifactStoreError("Unsupported hierarchy artifact version.")

        for key in (
            "historically_validated",
            "causal_driver_effects_established",
            "deployment_authorized",
        ):
            if payload[key] is not False:
                raise TyreHierarchyArtifactStoreError(f"Unsupported artifact claim: {key}.")

        curves = tuple(
            TyreHierarchyCurve(
                compound=TyreDegradationCompound(entry["compound"]),
                curve=decode_curve(entry["curve"]),
                minimum_observed_age_laps=(entry["minimum_observed_age_laps"]),
                maximum_observed_age_laps=(entry["maximum_observed_age_laps"]),
            )
            for entry in payload["curves"]
        )

        effects = tuple(decode_effect(entry) for entry in payload["effects"])

        artifact = TyreHierarchyArtifact(
            model_fingerprint=payload["model_fingerprint"],
            adjusted_dataset_fingerprint=(payload["adjusted_dataset_fingerprint"]),
            configuration_fingerprint=(payload["configuration_fingerprint"]),
            circuit_inventory_fingerprint=(payload["circuit_inventory_fingerprint"]),
            model_kind=TyreDegradationModelKind(payload["model_kind"]),
            maximum_prediction_age_laps=(payload["maximum_prediction_age_laps"]),
            maximum_degradation_seconds=(payload["maximum_degradation_seconds"]),
            maximum_absolute_adjustment=(payload["maximum_absolute_adjustment"]),
            allow_extrapolation=payload["allow_extrapolation"],
            curves=curves,
            effects=effects,
        )

        if encode_hierarchy_artifact(artifact) != encoded:
            raise TyreHierarchyArtifactStoreError("Noncanonical or unexpected artifact fields.")

        return artifact

    except TyreHierarchyArtifactStoreError:
        raise

    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise TyreHierarchyArtifactStoreError("Invalid hierarchy artifact.") from exc


class TyreHierarchyArtifactStore:
    """Atomic, content-addressed hierarchy artifact persistence."""

    def __init__(
        self,
        directory: Path | str,
    ) -> None:
        self.directory = Path(directory)

    def path_for(self, digest: str) -> Path:
        validate_digest("artifact_digest", digest)

        return self.directory / f"{digest}.json"

    def save(
        self,
        artifact: TyreHierarchyArtifact,
    ) -> str:
        encoded = encode_hierarchy_artifact(artifact)

        if len(encoded) > MAXIMUM_ARTIFACT_BYTES:
            raise TyreHierarchyArtifactStoreError("Hierarchy artifact exceeds size limit.")

        digest = hashlib.sha256(encoded).hexdigest()

        destination = self.path_for(digest)

        temporary: Path | None = None

        try:
            self.directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            if destination.exists():
                if self.load(digest) != artifact:
                    raise TyreHierarchyArtifactStoreError("Existing artifact content mismatch.")

                return digest

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.directory,
                prefix=".hierarchy-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)

                stream.write(encoded)
                stream.flush()

                os.fsync(stream.fileno())

            os.replace(temporary, destination)

            if self.load(digest) != artifact:
                raise TyreHierarchyArtifactStoreError("Persisted hierarchy verification failed.")

            return digest

        except OSError as exc:
            raise TyreHierarchyArtifactStoreError("Unable to save hierarchy artifact.") from exc

        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(
        self,
        digest: str,
    ) -> TyreHierarchyArtifact:
        path = self.path_for(digest)

        try:
            with path.open("rb") as stream:
                encoded = stream.read(MAXIMUM_ARTIFACT_BYTES + 1)

        except OSError as exc:
            raise TyreHierarchyArtifactStoreError("Unable to read hierarchy artifact.") from exc

        if len(encoded) > MAXIMUM_ARTIFACT_BYTES:
            raise TyreHierarchyArtifactStoreError("Hierarchy artifact exceeds size limit.")

        actual = hashlib.sha256(encoded).hexdigest()

        if actual != digest:
            raise TyreHierarchyArtifactStoreError("Hierarchy artifact digest mismatch.")

        return decode_hierarchy_artifact(encoded)
