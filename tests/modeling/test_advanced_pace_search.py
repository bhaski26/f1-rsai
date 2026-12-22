from dataclasses import replace

import pytest

from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
    AdvancedPaceModelKind,
)
from f1_rsai.modeling.advanced_pace_search import (
    LEARNED_MODEL_KINDS,
    AdvancedPaceFoldScore,
    AdvancedPaceSearchConfig,
    AdvancedPaceSearchScore,
    build_default_search_space,
    default_search_candidates,
    limit_model_candidates,
    validate_search_budget,
)


@pytest.mark.parametrize(
    "changes",
    [
        {"maximum_candidates_per_model": 0},
        {"maximum_candidates_per_model": True},
        {"maximum_folds": 0},
        {"minimum_folds": 1},
        {"minimum_folds": 6},
        {"maximum_total_fits": 0},
    ],
)
def test_invalid_search_config(changes):
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceSearchConfig(**changes)


def test_search_config_fingerprint():
    config = AdvancedPaceSearchConfig()

    assert config.fingerprint == config.fingerprint

    changed = replace(
        config,
        maximum_folds=4,
    )

    assert changed.fingerprint != config.fingerprint


@pytest.mark.parametrize(
    ("kind", "count"),
    [
        (AdvancedPaceModelKind.RIDGE, 6),
        (AdvancedPaceModelKind.RANDOM_FOREST, 27),
        (AdvancedPaceModelKind.EXTRA_TREES, 27),
        (
            AdvancedPaceModelKind.HIST_GRADIENT_BOOSTING,
            36,
        ),
    ],
)
def test_search_inventory(kind, count):
    candidates = default_search_candidates(AdvancedPaceModelConfig(kind=kind))

    assert len(candidates) == count

    assert len({candidate.fingerprint for candidate in candidates}) == count


@pytest.mark.parametrize(
    "kind",
    [
        AdvancedPaceModelKind.LAST_LAP,
        AdvancedPaceModelKind.ROLLING_MEDIAN,
    ],
)
def test_baseline_search_rejected(kind):
    with pytest.raises(AdvancedPaceModelError):
        default_search_candidates(AdvancedPaceModelConfig(kind=kind))


def test_default_search_space():
    candidates = build_default_search_space(AdvancedPaceSearchConfig())

    assert len(candidates) == 42

    assert {candidate.kind for candidate in candidates} == set(LEARNED_MODEL_KINDS)


def test_deterministic_search_space():
    config = AdvancedPaceSearchConfig()

    assert build_default_search_space(config) == build_default_search_space(config)


def test_candidate_limiting():
    candidates = default_search_candidates(
        AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE)
    )

    limited = limit_model_candidates(
        candidates,
        3,
    )

    assert len(limited) == 3
    assert limited[0] == candidates[0]
    assert limited[-1] == candidates[-1]


def test_single_candidate_limit():
    candidates = default_search_candidates(
        AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE)
    )

    assert (
        limit_model_candidates(
            candidates,
            1,
        )
        == candidates[:1]
    )


def test_duplicate_candidates_rejected():
    candidate = AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE)

    with pytest.raises(
        AdvancedPaceModelError,
        match="Duplicate",
    ):
        limit_model_candidates(
            (candidate, candidate),
            2,
        )


def test_empty_candidates_rejected():
    with pytest.raises(AdvancedPaceModelError):
        limit_model_candidates((), 2)


def test_valid_search_budget():
    config = AdvancedPaceSearchConfig()

    assert (
        validate_search_budget(
            candidate_count=42,
            fold_count=5,
            config=config,
        )
        == 210
    )


def test_exceeded_search_budget():
    config = AdvancedPaceSearchConfig(maximum_total_fits=10)

    with pytest.raises(
        AdvancedPaceModelError,
        match="budget exceeded",
    ):
        validate_search_budget(
            candidate_count=6,
            fold_count=2,
            config=config,
        )


@pytest.mark.parametrize(
    "fold_count",
    [0, 1, 6],
)
def test_invalid_fold_count(fold_count):
    with pytest.raises(AdvancedPaceModelError):
        validate_search_budget(
            candidate_count=4,
            fold_count=fold_count,
            config=AdvancedPaceSearchConfig(),
        )


def make_fold_score(
    number,
    mae,
    rmse,
    validation_races=1,
):
    return AdvancedPaceFoldScore(
        fold_number=number,
        training_partition_fingerprint="a" * 64,
        validation_partition_fingerprint="b" * 64,
        training_races=3,
        validation_races=validation_races,
        training_rows=300,
        validation_rows=100 * validation_races,
        macro_mae_seconds=mae,
        macro_rmse_seconds=rmse,
    )


def test_race_weighted_score():
    score = AdvancedPaceSearchScore(
        configuration=AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE),
        folds=(
            make_fold_score(1, 1.0, 2.0),
            make_fold_score(2, 3.0, 4.0, 3),
        ),
    )

    assert score.mean_macro_mae_seconds == pytest.approx(2.5)

    assert score.mean_macro_rmse_seconds == pytest.approx(3.5)


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_fold_score(value):
    with pytest.raises(AdvancedPaceModelError):
        make_fold_score(1, value, 1.0)


def test_duplicate_fold_numbers():
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceSearchScore(
            configuration=AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE),
            folds=(
                make_fold_score(1, 1.0, 1.0),
                make_fold_score(1, 1.0, 1.0),
            ),
        )


def test_empty_fold_scores():
    with pytest.raises(AdvancedPaceModelError):
        AdvancedPaceSearchScore(
            configuration=AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE),
            folds=(),
        )


def test_ranking_primary_metric():
    config = AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE)

    first = AdvancedPaceSearchScore(
        configuration=config,
        folds=(make_fold_score(1, 1.0, 3.0),),
    )

    second = AdvancedPaceSearchScore(
        configuration=config,
        folds=(make_fold_score(1, 2.0, 2.0),),
    )

    assert first.ranking_key < second.ranking_key


def test_ranking_secondary_metric():
    config = AdvancedPaceModelConfig(kind=AdvancedPaceModelKind.RIDGE)

    first = AdvancedPaceSearchScore(
        configuration=config,
        folds=(make_fold_score(1, 1.0, 2.0),),
    )

    second = AdvancedPaceSearchScore(
        configuration=config,
        folds=(make_fold_score(1, 1.0, 3.0),),
    )

    assert first.ranking_key < second.ranking_key
