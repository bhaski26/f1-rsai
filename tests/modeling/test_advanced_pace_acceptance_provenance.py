import pytest
from test_advanced_pace_final_evaluation import (
    make_candidates,
    make_config,
)
from test_advanced_pace_tuning import (
    make_dataset,
)

from f1_rsai.modeling.advanced_pace_acceptance import (
    AdvancedPaceAcceptanceEvaluator,
    AdvancedPaceEvidenceKind,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_evaluation_split import (
    AdvancedPaceEvaluationSplitter,
)
from f1_rsai.modeling.advanced_pace_final_evaluation import (
    AdvancedPaceFinalEvaluator,
)


@pytest.fixture(scope="module")
def split():
    return AdvancedPaceEvaluationSplitter().split(make_dataset())


@pytest.fixture(scope="module")
def evaluation(split):
    return AdvancedPaceFinalEvaluator(make_config()).evaluate(
        split,
        candidates=make_candidates(),
    )


def test_correct_calibration_provenance(
    split,
    evaluation,
):
    report = AdvancedPaceAcceptanceEvaluator().evaluate(
        evaluation,
        evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
        training_races=split.train.race_count,
        calibration_races=split.calibration.race_count,
    )

    assert not report.accepted


@pytest.mark.parametrize(
    "additional_races",
    [
        1,
        5,
        100,
    ],
)
def test_inflated_calibration_inventory_rejected(
    split,
    evaluation,
    additional_races,
):
    with pytest.raises(
        AdvancedPaceModelError,
        match="Calibration race count",
    ):
        AdvancedPaceAcceptanceEvaluator().evaluate(
            evaluation,
            evidence_kind=(AdvancedPaceEvidenceKind.SYNTHETIC),
            training_races=split.train.race_count,
            calibration_races=(split.calibration.race_count + additional_races),
        )
