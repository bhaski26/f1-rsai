"""Strict JSON serialization and atomic tyre artifact persistence."""

import json
import os
import tempfile
from pathlib import Path
from typing import cast

from filelock import FileLock

from f1_rsai.modeling.tyre_artifact_contract import (
    TYRE_ARTIFACT_SCHEMA_VERSION,
    TYRE_ARTIFACT_VERSION,
    TyreArtifactCurve,
    TyreArtifactCurveStatus,
    TyreArtifactError,
    TyreArtifactEvidence,
    TyreArtifactNotFound,
    TyreModelArtifact,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationCurve,
    TyreDegradationError,
    TyreDegradationModelKind,
    validate_digest,
)

MAXIMUM_ARTIFACT_BYTES = 1024 * 1024


def _mapping(
    value: object,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TyreArtifactError("Expected a JSON object.")

    if any(not isinstance(key, str) for key in value):
        raise TyreArtifactError("JSON object keys must be strings.")

    return cast(
        dict[str, object],
        value,
    )


def _string(
    value: object,
) -> str:
    if not isinstance(value, str):
        raise TyreArtifactError("Expected a JSON string.")

    return value


def _integer(
    value: object,
) -> int:
    if type(value) is not int:
        raise TyreArtifactError("Expected a JSON integer.")

    return value


def _number(
    value: object,
) -> float:
    if type(value) not in (int, float):
        raise TyreArtifactError("Expected a JSON number.")

    return float(cast(int | float, value))


def _optional_string(
    value: object,
) -> str | None:
    if value is None:
        return None

    return _string(value)


def _optional_number(
    value: object,
) -> float | None:
    if value is None:
        return None

    return _number(value)


def _reject_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}

    for key, value in pairs:
        if key in result:
            raise TyreArtifactError(f"Duplicate JSON key: {key}.")

        result[key] = value

    return result


def _reject_nonfinite_constant(
    value: str,
) -> object:
    raise TyreArtifactError(f"Unsupported JSON numeric constant: {value}.")


def _decode_curve(
    value: object,
) -> TyreDegradationCurve:
    payload = _mapping(value)

    return TyreDegradationCurve(
        kind=TyreDegradationModelKind(_string(payload["kind"])),
        linear_rate_seconds_per_lap=_number(payload["linear_rate_seconds_per_lap"]),
        quadratic_rate_seconds_per_lap_squared=_number(
            payload["quadratic_rate_seconds_per_lap_squared"]
        ),
        exponential_scale_seconds=_number(payload["exponential_scale_seconds"]),
        exponential_growth_per_lap=_number(payload["exponential_growth_per_lap"]),
        cliff_age_laps=_optional_number(payload["cliff_age_laps"]),
        cliff_rate_seconds_per_lap=_number(payload["cliff_rate_seconds_per_lap"]),
    )


def _decode_entry(
    value: object,
) -> TyreArtifactCurve:
    payload = _mapping(value)

    return TyreArtifactCurve(
        compound=TyreDegradationCompound(_string(payload["compound"])),
        status=TyreArtifactCurveStatus(_string(payload["status"])),
        curve=_decode_curve(payload["curve"]),
        minimum_observed_age_laps=_integer(payload["minimum_observed_age_laps"]),
        maximum_observed_age_laps=_integer(payload["maximum_observed_age_laps"]),
        training_observations=_integer(payload["training_observations"]),
        training_stints=_integer(payload["training_stints"]),
        training_races=_integer(payload["training_races"]),
        training_dataset_fingerprint=_string(payload["training_dataset_fingerprint"]),
    )


def encode_tyre_artifact(
    artifact: TyreModelArtifact,
) -> bytes:
    envelope = {
        "fingerprint": artifact.fingerprint(),
        "artifact": artifact.payload(),
    }

    encoded = json.dumps(
        envelope,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

    if len(encoded) > MAXIMUM_ARTIFACT_BYTES:
        raise TyreArtifactError("Tyre artifact exceeds maximum serialized size.")

    return encoded


def decode_tyre_artifact(
    encoded: bytes,
) -> TyreModelArtifact:
    if not encoded:
        raise TyreArtifactError("Empty tyre artifact.")

    if len(encoded) > MAXIMUM_ARTIFACT_BYTES:
        raise TyreArtifactError("Tyre artifact exceeds maximum serialized size.")

    try:
        envelope = _mapping(
            json.loads(
                encoded.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_constant,
            )
        )

        if set(envelope) != {
            "fingerprint",
            "artifact",
        }:
            raise TyreArtifactError("Invalid artifact envelope.")

        expected_fingerprint = _string(envelope["fingerprint"])

        validate_digest(
            "artifact_fingerprint",
            expected_fingerprint,
        )

        payload = _mapping(envelope["artifact"])

        schema_version = _integer(payload["schema_version"])

        if schema_version != TYRE_ARTIFACT_SCHEMA_VERSION:
            raise TyreArtifactError("Unsupported tyre artifact schema version.")

        if payload["artifact_version"] != TYRE_ARTIFACT_VERSION:
            raise TyreArtifactError("Unsupported tyre artifact version.")

        for flag in (
            "allow_extrapolation",
            "historical_acceptance_established",
            "deployment_authorized",
        ):
            if payload[flag] is not False:
                raise TyreArtifactError(f"Unauthorized artifact flag: {flag}.")

        raw_curves = payload["curves"]

        if not isinstance(raw_curves, list):
            raise TyreArtifactError("Artifact curves must be a JSON array.")

        artifact = TyreModelArtifact(
            schema_version=schema_version,
            model_kind=TyreDegradationModelKind(_string(payload["model_kind"])),
            evidence=TyreArtifactEvidence(_string(payload["evidence"])),
            fitted_model_fingerprint=_string(payload["fitted_model_fingerprint"]),
            training_dataset_fingerprint=_string(payload["training_dataset_fingerprint"]),
            evaluation_fingerprint=_optional_string(payload["evaluation_fingerprint"]),
            maximum_prediction_age_laps=_number(payload["maximum_prediction_age_laps"]),
            maximum_degradation_seconds=_number(payload["maximum_degradation_seconds"]),
            curves=tuple(_decode_entry(entry) for entry in raw_curves),
        )

        if artifact.payload() != payload:
            raise TyreArtifactError("Artifact payload contains unexpected or inconsistent fields.")

        if artifact.fingerprint() != expected_fingerprint:
            raise TyreArtifactError("Tyre artifact fingerprint mismatch.")

        return artifact

    except TyreArtifactError:
        raise

    except (
        UnicodeError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        OverflowError,
    ) as error:
        raise TyreArtifactError("Invalid serialized tyre artifact.") from error


class TyreArtifactStore:
    """Immutable, content-addressed tyre artifact storage."""

    def __init__(
        self,
        directory: Path,
    ) -> None:
        self.directory = Path(directory)

    def path_for(
        self,
        fingerprint: str,
    ) -> Path:
        try:
            validate_digest(
                "artifact_fingerprint",
                fingerprint,
            )

        except TyreDegradationError as error:
            raise TyreArtifactError("Invalid artifact storage identifier.") from error

        return self.directory / f"{fingerprint}.json"

    def save(
        self,
        artifact: TyreModelArtifact,
    ) -> str:
        fingerprint = artifact.fingerprint()

        encoded = encode_tyre_artifact(artifact)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination = self.path_for(fingerprint)

        lock = FileLock(
            str(destination) + ".lock",
            timeout=30,
        )

        with lock:
            if destination.exists():
                existing = self.load(fingerprint)

                if existing != artifact:
                    raise TyreArtifactError("Existing artifact content mismatch.")

                return fingerprint

            temporary_path: Path | None = None

            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=self.directory,
                    prefix=".tyre-artifact-",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)

                    handle.write(encoded)
                    handle.flush()

                    os.fsync(handle.fileno())

                os.replace(
                    temporary_path,
                    destination,
                )

            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

        return fingerprint

    def load(
        self,
        fingerprint: str,
    ) -> TyreModelArtifact:
        path = self.path_for(fingerprint)

        try:
            with path.open("rb") as handle:
                encoded = handle.read(MAXIMUM_ARTIFACT_BYTES + 1)

        except FileNotFoundError as error:
            raise TyreArtifactNotFound(f"Tyre artifact not found: {fingerprint}.") from error

        artifact = decode_tyre_artifact(encoded)

        if artifact.fingerprint() != fingerprint:
            raise TyreArtifactError("Artifact filename fingerprint mismatch.")

        return artifact
