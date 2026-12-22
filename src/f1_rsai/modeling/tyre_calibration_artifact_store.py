"""Canonical JSON persistence for tyre calibration evidence."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from f1_rsai.modeling.tyre_calibration_artifact import (
    TYRE_CALIBRATION_ARTIFACT_VERSION,
    TyreCalibrationArtifact,
    TyreCalibrationArtifactBuilder,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    TyreDegradationError,
    validate_digest,
)
from f1_rsai.modeling.tyre_hierarchy_artifact_store import (
    reject_duplicate_keys,
    reject_nonfinite,
)
from f1_rsai.modeling.tyre_uncertainty_contract import (
    TyreCalibrationDataset,
    TyreCalibrationObservation,
    TyreUncertaintyConfig,
)

MAXIMUM_CALIBRATION_ARTIFACT_BYTES = 128 * 1024 * 1024


class TyreCalibrationArtifactStoreError(TyreDegradationError):
    """Invalid or inaccessible calibration artifact."""


def encode_calibration_artifact(
    artifact: TyreCalibrationArtifact,
) -> bytes:
    return json.dumps(
        artifact.payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def decode_calibration_artifact(
    encoded: bytes,
) -> TyreCalibrationArtifact:
    if len(encoded) > MAXIMUM_CALIBRATION_ARTIFACT_BYTES:
        raise TyreCalibrationArtifactStoreError("Calibration artifact exceeds size limit.")

    try:
        payload = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_nonfinite,
        )

        if not isinstance(payload, dict):
            raise TyreCalibrationArtifactStoreError("Calibration artifact root must be an object.")

        if (
            type(payload["schema_version"]) is not int
            or payload["schema_version"] != TYRE_CALIBRATION_ARTIFACT_VERSION
        ):
            raise TyreCalibrationArtifactStoreError("Unsupported calibration artifact version.")

        for claim in (
            "historically_validated",
            "exchangeability_verified",
            "deployment_authorized",
        ):
            if payload[claim] is not False:
                raise TyreCalibrationArtifactStoreError(f"Unsupported calibration claim: {claim}.")

        config_payload = payload["configuration"]

        configuration = TyreUncertaintyConfig(
            miscoverage=config_payload["miscoverage"],
            minimum_calibration_races=(config_payload["minimum_calibration_races"]),
            minimum_calibration_observations=(config_payload["minimum_calibration_observations"]),
            allow_pooled_fallback=(config_payload["allow_pooled_fallback"]),
        )

        dataset_payload = payload["dataset"]

        observations = tuple(
            TyreCalibrationObservation(
                season=row["season"],
                round_number=row["round_number"],
                driver_id=row["driver_id"],
                stint_number=row["stint_number"],
                race_lap=row["race_lap"],
                compound=TyreDegradationCompound(row["compound"]),
                observed_degradation_seconds=(row["observed_degradation_seconds"]),
                predicted_degradation_seconds=(row["predicted_degradation_seconds"]),
                model_fingerprint=row["model_fingerprint"],
            )
            for row in dataset_payload["observations"]
        )

        training_races = tuple((race[0], race[1]) for race in dataset_payload["training_races"])

        dataset = TyreCalibrationDataset(
            model_fingerprint=(dataset_payload["model_fingerprint"]),
            source_dataset_fingerprint=(dataset_payload["source_dataset_fingerprint"]),
            training_races=training_races,
            observations=observations,
        )

        artifact = TyreCalibrationArtifactBuilder(configuration).build(
            dataset,
            inference_artifact_fingerprint=(payload["inference_artifact_fingerprint"]),
            model_fingerprint=payload["model_fingerprint"],
        )

        if encode_calibration_artifact(artifact) != encoded:
            raise TyreCalibrationArtifactStoreError(
                "Noncanonical or inconsistent calibration artifact."
            )

        return artifact

    except TyreCalibrationArtifactStoreError:
        raise

    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise TyreCalibrationArtifactStoreError("Invalid calibration artifact.") from exc


class TyreCalibrationArtifactStore:
    """Content-addressed calibration evidence storage."""

    def __init__(
        self,
        directory: Path | str,
    ) -> None:
        self.directory = Path(directory)

    def path_for(self, digest: str) -> Path:
        validate_digest(
            "calibration_artifact_digest",
            digest,
        )

        return self.directory / f"{digest}.json"

    def save(
        self,
        artifact: TyreCalibrationArtifact,
    ) -> str:
        encoded = encode_calibration_artifact(artifact)

        if len(encoded) > MAXIMUM_CALIBRATION_ARTIFACT_BYTES:
            raise TyreCalibrationArtifactStoreError("Calibration artifact exceeds size limit.")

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
                    raise TyreCalibrationArtifactStoreError(
                        "Existing calibration artifact mismatch."
                    )

                return digest

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.directory,
                prefix=".calibration-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)

                stream.write(encoded)
                stream.flush()

                os.fsync(stream.fileno())

            os.replace(
                temporary,
                destination,
            )

            if self.load(digest) != artifact:
                raise TyreCalibrationArtifactStoreError(
                    "Calibration persistence verification failed."
                )

            return digest

        except OSError as exc:
            raise TyreCalibrationArtifactStoreError(
                "Unable to persist calibration artifact."
            ) from exc

        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(
        self,
        digest: str,
    ) -> TyreCalibrationArtifact:
        path = self.path_for(digest)

        try:
            with path.open("rb") as stream:
                encoded = stream.read(MAXIMUM_CALIBRATION_ARTIFACT_BYTES + 1)

        except OSError as exc:
            raise TyreCalibrationArtifactStoreError("Unable to read calibration artifact.") from exc

        if len(encoded) > MAXIMUM_CALIBRATION_ARTIFACT_BYTES:
            raise TyreCalibrationArtifactStoreError("Calibration artifact exceeds size limit.")

        if hashlib.sha256(encoded).hexdigest() != digest:
            raise TyreCalibrationArtifactStoreError("Calibration artifact digest mismatch.")

        return decode_calibration_artifact(encoded)
