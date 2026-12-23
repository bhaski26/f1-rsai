"""Tyre-aware differential lap pace forecasting for pit strategies."""

from dataclasses import dataclass
from math import isclose

from f1_rsai.modeling.pit_compound_normalization import (
    PitCompoundNormalizer,
    PitCompoundPaceChange,
    PitCompoundState,
)
from f1_rsai.modeling.pit_early_age_bridge import (
    PitDegradationPrediction,
    PitEarlyAgeBridge,
    PitEarlyAgePolicy,
)
from f1_rsai.modeling.pit_offset_reference import (
    PitOffsetDomainError,
    PitOffsetReferenceResult,
    PitOffsetReferenceTranslator,
)
from f1_rsai.modeling.pit_race_time_contract import (
    PitPaceAnchor,
    PitRaceTimeConfig,
    PitRaceTimeError,
)
from f1_rsai.modeling.pit_strategy_contract import (
    StrategyTyreSet,
    validate_dry_compound,
)
from f1_rsai.modeling.tyre_compound_offset_contract import (
    TyreCompoundOffsetResult,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationCompound,
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)
from f1_rsai.modeling.tyre_hierarchy_inference import (
    TyreHierarchyInferenceEngine,
    TyreHierarchyInferenceRequest,
)

REFERENCE_AGE_LAPS = 1.0


@dataclass(frozen=True, slots=True)
class PitLapPaceEstimate:
    """One future lap with explicit differential pace components."""

    configuration: PitRaceTimeConfig
    anchor: PitPaceAnchor
    anchor_prediction: PitDegradationPrediction
    tyre_prediction: PitDegradationPrediction
    offsets: TyreCompoundOffsetResult | None

    race_lap: int
    tyre_set_id: str

    compound_change_seconds: float
    degradation_change_seconds: float
    fuel_change_seconds: float
    track_change_seconds: float
    lap_time_seconds: float
    reference_translation: PitOffsetReferenceResult | None = None
    normalized_change: PitCompoundPaceChange | None = None

    def __post_init__(self) -> None:
        validate_integer(
            "race_lap",
            self.race_lap,
            minimum=self.anchor.race_lap + 1,
        )

        if not isinstance(self.tyre_set_id, str):
            raise PitRaceTimeError("Invalid tyre-set identifier.")

        if not self.tyre_set_id.strip():
            raise PitRaceTimeError("Empty tyre-set identifier.")

        baseline = self.anchor_prediction
        scenario = self.tyre_prediction

        if baseline.artifact_fingerprint != scenario.artifact_fingerprint:
            raise PitRaceTimeError("Tyre artifact mismatch.")

        for prediction in (baseline, scenario):
            request = prediction.request

            if request.driver_id != self.anchor.driver_id:
                raise PitRaceTimeError("Driver provenance mismatch.")

            if request.circuit_id != self.anchor.circuit_id:
                raise PitRaceTimeError("Circuit provenance mismatch.")

            if request.reference_age_laps != REFERENCE_AGE_LAPS:
                raise PitRaceTimeError("Reference age mismatch.")

        if baseline.request.tyre_age_laps != self.anchor.tyre_age_laps:
            raise PitRaceTimeError("Anchor tyre age mismatch.")

        expected_degradation = scenario.degradation_seconds - baseline.degradation_seconds

        if self.degradation_change_seconds != expected_degradation:
            raise PitRaceTimeError("Degradation change mismatch.")

        baseline_compound = baseline.request.compound
        scenario_compound = scenario.request.compound

        if baseline_compound is scenario_compound:
            if self.reference_translation is not None:
                raise PitRaceTimeError("Unexpected same-compound translation.")

            expected_compound = 0.0
        else:
            if self.offsets is None:
                raise PitRaceTimeError("Compound offsets are required.")

            if self.offsets.configuration.reference_age_laps == REFERENCE_AGE_LAPS:
                if self.reference_translation is not None:
                    raise PitRaceTimeError("Unexpected age-one translation.")

                expected_compound = self.offsets.difference(
                    baseline_compound,
                    scenario_compound,
                )
            else:
                translation = self.reference_translation

                if translation is None:
                    raise PitRaceTimeError("Reference translation is required.")

                if translation.offsets != self.offsets:
                    raise PitRaceTimeError("Reference translation offset mismatch.")

                for translated, original in (
                    (translation.baseline, baseline),
                    (translation.scenario, scenario),
                ):
                    if translated.artifact_fingerprint != original.artifact_fingerprint:
                        raise PitRaceTimeError("Reference translation artifact mismatch.")

                    if translated.request.compound is not original.request.compound:
                        raise PitRaceTimeError("Reference translation compound mismatch.")

                    if translated.request.driver_id != original.request.driver_id:
                        raise PitRaceTimeError("Reference translation driver mismatch.")

                    if translated.request.circuit_id != original.request.circuit_id:
                        raise PitRaceTimeError("Reference translation circuit mismatch.")

                expected_compound = translation.translated_difference_seconds

        if self.compound_change_seconds != expected_compound:
            raise PitRaceTimeError("Compound change mismatch.")

        if self.normalized_change is not None:
            normalized = self.normalized_change

            for state, prediction in (
                (normalized.baseline, baseline),
                (normalized.scenario, scenario),
            ):
                if state.artifact_fingerprint != prediction.artifact_fingerprint:
                    raise PitRaceTimeError("Normalized artifact mismatch.")

                request = prediction.request

                if (
                    state.state.compound is not request.compound
                    or state.state.tyre_age_laps != request.tyre_age_laps
                    or state.state.driver_id != request.driver_id
                    or state.state.circuit_id != request.circuit_id
                ):
                    raise PitRaceTimeError("Normalized tyre state mismatch.")

            expected_reference = (
                REFERENCE_AGE_LAPS
                if self.offsets is None
                else float(self.offsets.configuration.reference_age_laps)
            )

            if normalized.baseline.reference_age_laps != expected_reference:
                raise PitRaceTimeError("Normalized reference age mismatch.")

            expected_offset_fingerprint = (
                None
                if baseline_compound is scenario_compound or self.offsets is None
                else self.offsets.fingerprint()
            )

            if normalized.compound_offset_fingerprint != expected_offset_fingerprint:
                raise PitRaceTimeError("Normalized offset provenance mismatch.")

            if not isclose(
                normalized.total_change_seconds,
                self.tyre_change_seconds,
                rel_tol=1e-10,
                abs_tol=1e-10,
            ):
                raise PitRaceTimeError("Signed normalization mismatch.")

        elapsed_laps = self.race_lap - self.anchor.race_lap

        expected_fuel = -elapsed_laps * self.configuration.fuel_effect_seconds_per_lap

        expected_track = elapsed_laps * self.configuration.track_evolution_seconds_per_lap

        if self.fuel_change_seconds != expected_fuel:
            raise PitRaceTimeError("Fuel change mismatch.")

        if self.track_change_seconds != expected_track:
            raise PitRaceTimeError("Track change mismatch.")

        for name, value in (
            ("compound_change_seconds", self.compound_change_seconds),
            ("degradation_change_seconds", self.degradation_change_seconds),
            ("fuel_change_seconds", self.fuel_change_seconds),
            ("track_change_seconds", self.track_change_seconds),
        ):
            validate_finite_number(name, value)

        tyre_limit = self.configuration.maximum_absolute_tyre_change_seconds

        if (
            max(
                abs(self.compound_change_seconds),
                abs(self.degradation_change_seconds),
                abs(self.tyre_change_seconds),
            )
            > tyre_limit
        ):
            raise PitRaceTimeError("Tyre change exceeds supported domain.")

        context_limit = self.configuration.maximum_absolute_context_change_seconds

        if (
            max(
                abs(self.fuel_change_seconds),
                abs(self.track_change_seconds),
                abs(self.context_change_seconds),
            )
            > context_limit
        ):
            raise PitRaceTimeError("Context change exceeds supported domain.")

        expected_pace = (
            self.anchor.lap_time_seconds + self.tyre_change_seconds + self.context_change_seconds
        )

        if self.lap_time_seconds != expected_pace:
            raise PitRaceTimeError("Lap pace composition mismatch.")

        validate_finite_number(
            "lap_time_seconds",
            self.lap_time_seconds,
            minimum=self.configuration.minimum_lap_time_seconds,
            maximum=self.configuration.maximum_lap_time_seconds,
        )

    @property
    def tyre_change_seconds(self) -> float:
        return self.compound_change_seconds + self.degradation_change_seconds

    @property
    def context_change_seconds(self) -> float:
        return self.fuel_change_seconds + self.track_change_seconds

    @property
    def compound(self) -> TyreDegradationCompound:
        return self.tyre_prediction.request.compound

    @property
    def tyre_age_laps(self) -> float:
        return self.tyre_prediction.request.tyre_age_laps

    @property
    def deployment_authorized(self) -> bool:
        return False

    def payload(self) -> dict[str, object]:
        return {
            "configuration_fingerprint": self.configuration.fingerprint(),
            "anchor_fingerprint": self.anchor.fingerprint(),
            "anchor_prediction_fingerprint": (self.anchor_prediction.fingerprint()),
            "tyre_prediction_fingerprint": (self.tyre_prediction.fingerprint()),
            "offset_fingerprint": (None if self.offsets is None else self.offsets.fingerprint()),
            "normalized_change_fingerprint": (
                None if self.normalized_change is None else self.normalized_change.fingerprint()
            ),
            "reference_translation_fingerprint": (
                None
                if self.reference_translation is None
                else self.reference_translation.fingerprint()
            ),
            "race_lap": self.race_lap,
            "tyre_set_id": self.tyre_set_id,
            "compound": self.compound.value,
            "tyre_age_laps": self.tyre_age_laps,
            "compound_change_seconds": self.compound_change_seconds,
            "degradation_change_seconds": self.degradation_change_seconds,
            "fuel_change_seconds": self.fuel_change_seconds,
            "track_change_seconds": self.track_change_seconds,
            "lap_time_seconds": self.lap_time_seconds,
            "coverage_calibrated": False,
            "historically_validated": False,
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


class PitLapPaceEngine:
    """Forecast clean-air lap pace relative to a known pace anchor."""

    def _predict_degradation(
        self,
        request: TyreHierarchyInferenceRequest,
    ) -> PitDegradationPrediction:
        if self.early_age_bridge is not None:
            return self.early_age_bridge.predict(request)

        return self.inference.predict(request)

    def __init__(
        self,
        inference: TyreHierarchyInferenceEngine,
        anchor: PitPaceAnchor,
        anchor_compound: TyreDegradationCompound,
        *,
        offsets: TyreCompoundOffsetResult | None = None,
        configuration: PitRaceTimeConfig | None = None,
        early_age_policy: PitEarlyAgePolicy | None = None,
    ) -> None:
        validate_dry_compound(anchor_compound)

        self.inference = inference
        self.early_age_policy = early_age_policy
        self.early_age_bridge = (
            None if early_age_policy is None else PitEarlyAgeBridge(inference, early_age_policy)
        )
        self.anchor = anchor
        self.anchor_compound = anchor_compound
        self.offsets = offsets

        self.configuration = configuration if configuration is not None else PitRaceTimeConfig()

        validate_finite_number(
            "anchor_lap_time_seconds",
            anchor.lap_time_seconds,
            minimum=self.configuration.minimum_lap_time_seconds,
            maximum=self.configuration.maximum_lap_time_seconds,
        )

        if offsets is not None and (
            offsets.adjusted_dataset_fingerprint != inference.artifact.adjusted_dataset_fingerprint
        ):
            raise PitRaceTimeError("Compound offset training dataset mismatch.")

        self.translator = (
            None
            if offsets is None
            else PitOffsetReferenceTranslator(inference, offsets, early_age_policy=early_age_policy)
        )

        self.normalizer = PitCompoundNormalizer(
            inference, offsets=offsets, early_age_policy=early_age_policy
        )

        self.anchor_prediction = self._predict_tyre(
            anchor_compound,
            anchor.tyre_age_laps,
        )

    def _predict_tyre(
        self,
        compound: TyreDegradationCompound,
        age_laps: int,
    ) -> PitDegradationPrediction:
        return self._predict_degradation(
            TyreHierarchyInferenceRequest(
                compound=compound,
                driver_id=self.anchor.driver_id,
                circuit_id=self.anchor.circuit_id,
                tyre_age_laps=float(age_laps),
                reference_age_laps=REFERENCE_AGE_LAPS,
            )
        )

    def predict(
        self,
        *,
        race_lap: int,
        tyre: StrategyTyreSet,
        tyre_age_laps: int,
    ) -> PitLapPaceEstimate:
        validate_integer(
            "race_lap",
            race_lap,
            minimum=self.anchor.race_lap + 1,
        )

        validate_integer(
            "tyre_age_laps",
            tyre_age_laps,
            minimum=tyre.age_laps + 1,
        )

        translation: PitOffsetReferenceResult | None = None

        if tyre.compound is self.anchor_compound:
            compound_change = 0.0
        else:
            if self.offsets is None:
                raise PitOffsetDomainError("Cross-compound forecasting requires offsets.")

            if self.translator is None:
                raise PitRaceTimeError("Compound offset translator unavailable.")

            normalized = self.translator.translate(
                self.anchor_compound,
                tyre.compound,
                driver_id=self.anchor.driver_id,
                circuit_id=self.anchor.circuit_id,
            )

            compound_change = normalized.translated_difference_seconds

            if self.offsets.configuration.reference_age_laps != REFERENCE_AGE_LAPS:
                translation = normalized

        prediction = self._predict_tyre(
            tyre.compound,
            tyre_age_laps,
        )

        degradation_change = (
            prediction.degradation_seconds - self.anchor_prediction.degradation_seconds
        )

        normalized_change = self.normalizer.compare(
            PitCompoundState(
                compound=self.anchor_compound,
                tyre_age_laps=float(self.anchor.tyre_age_laps),
                driver_id=self.anchor.driver_id,
                circuit_id=self.anchor.circuit_id,
            ),
            PitCompoundState(
                compound=tyre.compound,
                tyre_age_laps=float(tyre_age_laps),
                driver_id=self.anchor.driver_id,
                circuit_id=self.anchor.circuit_id,
            ),
        )

        elapsed_laps = race_lap - self.anchor.race_lap

        fuel_change = -elapsed_laps * self.configuration.fuel_effect_seconds_per_lap

        track_change = elapsed_laps * self.configuration.track_evolution_seconds_per_lap

        pace = (
            self.anchor.lap_time_seconds
            + (compound_change + degradation_change)
            + (fuel_change + track_change)
        )

        return PitLapPaceEstimate(
            configuration=self.configuration,
            anchor=self.anchor,
            anchor_prediction=self.anchor_prediction,
            tyre_prediction=prediction,
            offsets=self.offsets,
            race_lap=race_lap,
            tyre_set_id=tyre.set_id,
            compound_change_seconds=compound_change,
            degradation_change_seconds=degradation_change,
            fuel_change_seconds=fuel_change,
            track_change_seconds=track_change,
            lap_time_seconds=pace,
            reference_translation=translation,
            normalized_change=normalized_change,
        )
