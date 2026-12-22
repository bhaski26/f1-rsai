from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1_rsai.data.race_context_split import (
    RaceContextChronologicalSplit,
    RaceContextCrossValidationConfig,
    RaceContextExpandingWindowSplitter,
)
from f1_rsai.modeling.advanced_pace_contract import (
    AdvancedPaceModelConfig,
    AdvancedPaceModelError,
)
from f1_rsai.modeling.advanced_pace_model import (
    AdvancedPaceModel,
)
from f1_rsai.modeling.advanced_pace_preprocessing import (
    FloatArray,
)
from f1_rsai.modeling.advanced_pace_uncertainty import (
    absolute_residuals,
)


@dataclass(frozen=True, slots=True)
class AdvancedPaceResidualRecord:
    fold_number: int

    season: int
    round_number: int

    driver_id: str

    feature_lap_number: int
    target_lap_number: int

    actual_seconds: float
    predicted_seconds: float
    absolute_residual_seconds: float

    @property
    def row_key(
        self,
    ) -> tuple[int, int, str, int]:
        return (
            self.season,
            self.round_number,
            self.driver_id,
            self.feature_lap_number,
        )


@dataclass(frozen=True, slots=True)
class AdvancedPaceResidualFold:
    fold_number: int

    training_partition_fingerprint: str
    validation_partition_fingerprint: str

    training_rows: int
    validation_rows: int

    records: tuple[AdvancedPaceResidualRecord, ...]


@dataclass(frozen=True, slots=True)
class AdvancedPaceResidualResult:
    model_configuration_fingerprint: str

    training_partition_fingerprint: str

    folds: tuple[AdvancedPaceResidualFold, ...]

    @property
    def records(
        self,
    ) -> tuple[AdvancedPaceResidualRecord, ...]:
        return tuple(record for fold in self.folds for record in fold.records)

    @property
    def row_count(self) -> int:
        return sum(len(fold.records) for fold in self.folds)

    @property
    def fold_count(self) -> int:
        return len(self.folds)

    @property
    def residuals(self) -> FloatArray:
        return np.asarray(
            [record.absolute_residual_seconds for record in self.records],
            dtype=np.float64,
        )

    def payload(self) -> dict[str, object]:
        residuals = self.residuals

        return {
            "model_configuration_fingerprint": (self.model_configuration_fingerprint),
            "training_partition_fingerprint": (self.training_partition_fingerprint),
            "fold_count": self.fold_count,
            "row_count": self.row_count,
            "mean_absolute_residual_seconds": float(np.mean(residuals)),
            "median_absolute_residual_seconds": float(np.median(residuals)),
            "maximum_absolute_residual_seconds": float(np.max(residuals)),
            "purpose": "development_diagnostics",
            "independent_calibration": False,
            "test_evaluated": False,
        }


class AdvancedPaceResidualCollector:
    """Collect chronological out-of-fold development residuals."""

    def __init__(
        self,
        cross_validation: RaceContextCrossValidationConfig | None = None,
        *,
        maximum_folds: int = 5,
    ) -> None:
        if type(maximum_folds) is not int or maximum_folds < 1:
            raise AdvancedPaceModelError("Maximum residual folds must be positive.")

        self.cross_validation = (
            RaceContextCrossValidationConfig() if cross_validation is None else cross_validation
        )

        self.maximum_folds = maximum_folds

    def collect(
        self,
        split: RaceContextChronologicalSplit,
        configuration: AdvancedPaceModelConfig,
    ) -> AdvancedPaceResidualResult:
        source = RaceContextExpandingWindowSplitter(self.cross_validation).split(split)

        selected = source[-self.maximum_folds :]

        folds: list[AdvancedPaceResidualFold] = []

        seen: set[tuple[int, int, str, int]] = set()

        allowed_races = set(split.train.race_keys)

        for fold in selected:
            if not (
                set(fold.train.race_keys).issubset(allowed_races)
                and set(fold.validation.race_keys).issubset(allowed_races)
            ):
                raise AdvancedPaceModelError("Residual fold contains external races.")

            model = AdvancedPaceModel(configuration).fit(fold.train)

            predicted = model.predict_partition(fold.validation)

            matrix = fold.validation.matrix()

            actual = np.asarray(
                matrix.target.to_numpy(),
                dtype=np.float64,
            )

            residuals = absolute_residuals(
                actual,
                predicted,
            )

            records: list[AdvancedPaceResidualRecord] = []

            for index, row in enumerate(fold.validation.dataset.rows):
                feature = row.feature_row

                race = feature.session.race

                record = AdvancedPaceResidualRecord(
                    fold_number=fold.fold_number,
                    season=race.season,
                    round_number=race.round_number,
                    driver_id=feature.driver_id,
                    feature_lap_number=(feature.feature_lap_number),
                    target_lap_number=(feature.target_lap_number),
                    actual_seconds=float(actual[index]),
                    predicted_seconds=float(predicted[index]),
                    absolute_residual_seconds=float(residuals[index]),
                )

                if record.row_key in seen:
                    raise AdvancedPaceModelError("Duplicate out-of-fold residual row.")

                seen.add(record.row_key)

                records.append(record)

            folds.append(
                AdvancedPaceResidualFold(
                    fold_number=fold.fold_number,
                    training_partition_fingerprint=(fold.train.fingerprint),
                    validation_partition_fingerprint=(fold.validation.fingerprint),
                    training_rows=fold.train.row_count,
                    validation_rows=(fold.validation.row_count),
                    records=tuple(records),
                )
            )

        return AdvancedPaceResidualResult(
            model_configuration_fingerprint=(configuration.fingerprint),
            training_partition_fingerprint=(split.train.fingerprint),
            folds=tuple(folds),
        )
