from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from f1_rsai.data.canonical_collection_manifest import (
    CanonicalCollectionError,
)
from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.historical_pace_experiment import (
    HistoricalPaceExperimentRunner,
)


@pytest.fixture
def components():
    builder = Mock()

    runner = Mock()

    splitter = Mock()

    acquisition = Mock()

    historical = SimpleNamespace(
        dataset=object(),
        fingerprint="1" * 64,
        payload=lambda: {
            "complete_acquisition": True,
        },
    )

    split = SimpleNamespace(
        fingerprint="2" * 64,
    )

    run = SimpleNamespace(
        artifact=SimpleNamespace(
            manifest=SimpleNamespace(
                experiment_fingerprint="3" * 64,
                fingerprint="4" * 64,
            ),
        ),
    )

    builder.build.return_value = historical

    splitter.split.return_value = split

    runner.run.return_value = run

    pipeline = HistoricalPaceExperimentRunner(
        builder,
        runner,
        splitter,
    )

    return SimpleNamespace(
        builder=builder,
        runner=runner,
        splitter=splitter,
        acquisition=acquisition,
        historical=historical,
        split=split,
        run=run,
        pipeline=pipeline,
    )


def test_historical_pipeline_execution(components):
    result = components.pipeline.run(
        components.acquisition,
        "5" * 64,
        test_season=2024,
    )

    components.builder.build.assert_called_once_with(
        components.acquisition,
        "5" * 64,
        require_complete=True,
    )

    components.splitter.split.assert_called_once_with(
        components.historical.dataset,
        test_season=2024,
    )

    components.acquisition.verify_publications.assert_called_once()

    components.runner.run.assert_called_once_with(
        components.split,
        evidence_kind=(AdvancedPaceEvidenceKind.HISTORICAL),
        candidates=None,
    )

    assert result.historical is components.historical
    assert result.split is components.split
    assert result.run is components.run


def test_incomplete_acquisition_blocks_training(components):
    components.builder.build.side_effect = CanonicalCollectionError(
        "Incomplete historical acquisition."
    )

    with pytest.raises(CanonicalCollectionError):
        components.pipeline.run(
            components.acquisition,
            "5" * 64,
        )

    components.splitter.split.assert_not_called()
    components.runner.run.assert_not_called()


def test_split_failure_blocks_training(components):
    components.splitter.split.side_effect = ValueError("Insufficient historical races.")

    with pytest.raises(ValueError):
        components.pipeline.run(
            components.acquisition,
            "5" * 64,
        )

    components.runner.run.assert_not_called()


def test_snapshot_verification_failure_blocks_training(
    components,
):
    components.acquisition.verify_publications.side_effect = RuntimeError(
        "Snapshot integrity failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Snapshot integrity failure",
    ):
        components.pipeline.run(
            components.acquisition,
            "5" * 64,
        )

    components.runner.run.assert_not_called()


def test_historical_result_provenance_payload(components):
    result = components.pipeline.run(
        components.acquisition,
        "5" * 64,
    )

    payload = result.payload()

    assert payload["historical_provenance_fingerprint"] == ("1" * 64)

    assert payload["split_fingerprint"] == "2" * 64

    assert payload["experiment_fingerprint"] == "3" * 64

    assert payload["artifact_manifest_fingerprint"] == ("4" * 64)

    assert payload["deployment_authorized"] is False
