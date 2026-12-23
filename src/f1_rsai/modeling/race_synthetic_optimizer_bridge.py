"""Connect synthetic fitted anchors to deterministic strategy optimization."""

from f1_rsai.modeling.pit_dynamic_forecast_factory import (
    PitDynamicForecastFactory,
)
from f1_rsai.modeling.pit_lap_pace import PitLapPaceEngine
from f1_rsai.modeling.pit_race_time import PitRaceTimeEvaluator
from f1_rsai.modeling.pit_strategy_contract import PitTrackCondition
from f1_rsai.modeling.pit_strategy_optimizer import PitStrategyOptimizer
from f1_rsai.modeling.race_phase5_inference_binding import (
    Phase5RaceInferenceBinding,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_synthetic_forecast_context import (
    SyntheticRaceForecastContext,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
)


class SyntheticFittedOptimizerBridge:
    """Construct a fitted optimizer from a synthetic forecast context."""

    def __init__(
        self,
        factory: PitDynamicForecastFactory,
        *,
        binding: Phase5RaceInferenceBinding | None = None,
    ) -> None:
        self.factory = factory
        self.binding = binding

        if binding is not None:
            if binding.inference.artifact.fingerprint() != factory.inference.artifact.fingerprint():
                raise RaceSimulationError("Synthetic optimizer inference artifact mismatch.")

            if binding.early_age_policy != factory.early_age_policy:
                raise RaceSimulationError("Synthetic optimizer early-age policy mismatch.")

    def validate_context(
        self,
        context: SyntheticRaceForecastContext,
    ) -> None:
        state = context.snapshot.race_state

        if state.track_condition is not PitTrackCondition.GREEN:
            raise RaceSimulationError("Synthetic fitted optimization requires green conditions.")

        if state.circuit_id != self.factory.pit_loss.circuit_profile.circuit_id:
            raise RaceSimulationError("Synthetic optimizer pit-loss circuit mismatch.")

        if self.binding is not None and (
            context.synthetic_anchor.binding_fingerprint != self.binding.fingerprint()
        ):
            raise RaceSimulationError("Synthetic anchor binding fingerprint mismatch.")

    def optimizer(
        self,
        context: SyntheticRaceForecastContext,
    ) -> PitStrategyOptimizer:
        self.validate_context(context)

        state = context.snapshot.race_state

        pace = PitLapPaceEngine(
            self.factory.inference,
            context.synthetic_anchor.anchor,
            state.current_tyre.compound,
            configuration=self.factory.pace_configuration,
            early_age_policy=self.factory.early_age_policy,
            offsets=self.factory.offsets,
        )

        evaluator = PitRaceTimeEvaluator(
            pace,
            self.factory.pit_loss,
            constraints=self.factory.constraints,
            synthetic_anchor_physical_age_laps=(context.physical_age_laps),
        )

        return PitStrategyOptimizer(
            evaluator,
            self.factory.optimization_configuration,
        )

    def context_fingerprint(
        self,
        context: SyntheticRaceForecastContext,
    ) -> str:
        self.validate_context(context)

        return degradation_fingerprint(
            {
                "context_fingerprint": context.fingerprint(),
                "inference_artifact_fingerprint": (self.factory.inference.artifact.fingerprint()),
                "verified_binding_fingerprint": (
                    None if self.binding is None else self.binding.fingerprint()
                ),
                "binding_verified": self.binding is not None,
                "pace_configuration": (self.factory.pace_configuration.payload()),
                "constraints": self.factory.constraints.payload(),
                "optimization_configuration": (self.factory.optimization_configuration.payload()),
                "early_age_policy": (
                    None
                    if self.factory.early_age_policy is None
                    else self.factory.early_age_policy.payload()
                ),
                "offsets_fingerprint": (
                    None if self.factory.offsets is None else self.factory.offsets.fingerprint()
                ),
                "forecast_kind": "synthetic_fitted_reference",
                "observed_anchor": False,
                "deployment_authorized": False,
            }
        )

    @property
    def deployment_authorized(self) -> bool:
        return False
