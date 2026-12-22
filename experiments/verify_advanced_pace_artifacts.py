from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from verify_advanced_pace_final_evaluation import (
    make_extended_dataset,
)
from verify_advanced_pace_tuning import (
    verification_candidates,
)

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_artifact_contract import (
    AdvancedPaceArtifactConflict,
    AdvancedPaceArtifactError,
    AdvancedPaceArtifactEvidence,
)
from f1_rsai.modeling.advanced_pace_artifact_store import (
    AdvancedPaceArtifactStore,
)
from f1_rsai.modeling.advanced_pace_diagnostics_pipeline import (
    AdvancedPaceDiagnosticsConfig,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_experiment_runner import (
    AdvancedPaceExperimentRunner,
    AdvancedPaceExperimentRunnerConfig,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluationConfig,
)
from f1_rsai.modeling.advanced_pace_importance import (
    AdvancedPaceImportanceConfig,
)
from f1_rsai.modeling.advanced_pace_search import (
    AdvancedPaceSearchConfig,
)
from f1_rsai.modeling.advanced_pace_test_registry import (
    AdvancedPaceTestRegistry,
    AdvancedPaceTestRunStatus,
)
from f1_rsai.modeling.advanced_pace_tuning import (
    AdvancedPaceTuningConfig,
)


def main() -> None:
    started = perf_counter()

    print("=" * 70)
    print("ADVANCED PACE ARTIFACT PERSISTENCE")
    print("=" * 70)

    print("Execution mode: offline")
    print("Authentication required: no")
    print("Evidence: synthetic")

    dataset = make_extended_dataset()

    test_season = max(row.feature_row.session.race.season for row in dataset.rows)

    split = AdvancedPaceEvaluationSplitter().split(
        dataset,
        test_season=test_season,
    )

    config = AdvancedPaceExperimentRunnerConfig(
        evaluation=AdvancedPaceFinalEvaluationConfig(
            tuning=AdvancedPaceTuningConfig(
                search=AdvancedPaceSearchConfig(
                    maximum_candidates_per_model=3,
                    maximum_folds=3,
                    minimum_folds=2,
                    maximum_total_fits=36,
                )
            )
        ),
        diagnostics=AdvancedPaceDiagnosticsConfig(
            importance=AdvancedPaceImportanceConfig(repeats=2)
        ),
    )

    with tempfile.TemporaryDirectory(prefix="f1-rsai-artifacts-") as temporary:
        root = Path(temporary)

        store = AdvancedPaceArtifactStore(root / "artifacts")

        registry = AdvancedPaceTestRegistry(root / "registry.sqlite3")

        runner = AdvancedPaceExperimentRunner(
            store,
            registry,
            config,
        )

        print()
        print("Executing registered experiment...")

        result = runner.run(
            split,
            evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
            candidates=verification_candidates(),
        )

        artifact = result.artifact

        manifest = artifact.manifest

        fingerprint = manifest.experiment_fingerprint

        manifest_fingerprint = manifest.fingerprint

        loaded = store.load(fingerprint)

        restored = store.load_trusted_model(
            fingerprint,
            trusted=True,
            expected_manifest_fingerprint=(manifest_fingerprint),
        )

        original_predictions = result.experiment.champion_model.predict_partition(split.validation)

        restored_predictions = restored.predict_partition(split.validation)

        repeated = store.save(result.experiment)

        duplicate_rejected = False

        try:
            runner.run(
                split,
                evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
                candidates=verification_candidates(),
            )
        except AdvancedPaceArtifactConflict:
            duplicate_rejected = True

        untrusted_rejected = False

        try:
            store.load_trusted_model(
                fingerprint,
                expected_manifest_fingerprint=(manifest_fingerprint),
            )
        except AdvancedPaceArtifactError:
            untrusted_rejected = True

        wrong_pin_rejected = False

        try:
            store.load_trusted_model(
                fingerprint,
                trusted=True,
                expected_manifest_fingerprint=("0" * 64),
            )
        except AdvancedPaceArtifactError:
            wrong_pin_rejected = True

        model_path = artifact.directory / "champion.joblib"

        original_bytes = model_path.read_bytes()

        tampering_rejected = False

        try:
            with model_path.open("ab") as handle:
                handle.write(b"tampered")

            try:
                store.load(fingerprint)
            except AdvancedPaceArtifactError:
                tampering_rejected = True

        finally:
            model_path.write_bytes(original_bytes)

        verified_again = store.load(fingerprint)

        checks = {
            "registered experiment completed": (
                result.registration.status is AdvancedPaceTestRunStatus.COMPLETED
            ),
            "experiment fingerprint preserved": (fingerprint == result.experiment.fingerprint),
            "manifest fingerprint": (len(manifest_fingerprint) == 64),
            "report round trip": (loaded.report == artifact.report),
            "manifest round trip": (loaded.manifest == manifest),
            "model configuration preserved": (
                restored.config.fingerprint == manifest.champion_configuration_fingerprint
            ),
            "model predictions preserved exactly": bool(
                np.array_equal(
                    original_predictions,
                    restored_predictions,
                )
            ),
            "training provenance preserved": (
                restored.fit_summary.training_partition_fingerprint == split.train.fingerprint
            ),
            "source provenance preserved": (
                manifest.source_dataset_fingerprint == dataset.source_dataset_fingerprint
            ),
            "split provenance preserved": (manifest.split_fingerprint == split.fingerprint),
            "evaluation provenance preserved": (
                manifest.evaluation_fingerprint == result.experiment.evaluation.fingerprint
            ),
            "diagnostic provenance preserved": (
                manifest.diagnostics_fingerprint == result.experiment.diagnostics.fingerprint
            ),
            "idempotent publication": (repeated.manifest == manifest),
            "duplicate final test rejected": (duplicate_rejected),
            "untrusted model rejected": (untrusted_rejected),
            "incorrect manifest pin rejected": (wrong_pin_rejected),
            "model tampering rejected": (tampering_rejected),
            "restored artifact verified": (verified_again.manifest == manifest),
            "synthetic evidence preserved": (
                manifest.evidence is AdvancedPaceArtifactEvidence.SYNTHETIC
            ),
            "deployment not authorized": (artifact.report["deployment_authorized"] is False),
            "runtime dependency inventory": (len(manifest.runtime_versions) == 7),
            "registration artifact linkage": (
                result.registration.experiment_fingerprint == fingerprint
            ),
        }

        print()
        print("ARTIFACT FILE INVENTORY")
        print("-" * 70)

        for entry in manifest.files:
            print(f"{entry.name:24s} | " f"bytes={entry.size_bytes}")

        print()
        print("VERIFICATION")
        print("-" * 70)

        for name, passed in checks.items():
            status = "PASS" if passed else "FAIL"

            print(f"{status} | {name}")

        print("-" * 70)

        print(f"Passed: {sum(checks.values())}/{len(checks)}")

        if not all(checks.values()):
            raise SystemExit(1)

        print()
        print("ARTIFACT SUMMARY")
        print("-" * 70)

        print(
            json.dumps(
                {
                    "experiment_fingerprint": (fingerprint),
                    "manifest_fingerprint": (manifest_fingerprint),
                    "champion": (manifest.champion_kind),
                    "evidence": (manifest.evidence.value),
                    "registry_status": (result.registration.status.value),
                    "model_round_trip_verified": True,
                    "deployment_authorized": False,
                    "real_model_performance_verified": False,
                    "elapsed_seconds": round(
                        perf_counter() - started,
                        3,
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )

    print()
    print("Temporary verification artifacts removed.")

    print("ADVANCED PACE ARTIFACT PERSISTENCE: PASS")


if __name__ == "__main__":
    main()
