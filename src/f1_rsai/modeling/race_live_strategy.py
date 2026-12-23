"""Telemetry-conditioned research strategy decisions using Phase 7 branching."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from f1_rsai.data.canonical_race import (
    SessionIdentity,
    TyreCompound,
)
from f1_rsai.data.telemetry_state_contract import (
    ObservationStatus,
    ObservedRaceState,
)
from f1_rsai.data.telemetry_stream import TelemetryView
from f1_rsai.modeling.pit_strategy_contract import PlannedPitStop
from f1_rsai.modeling.race_counterfactual import CounterfactualStrategy
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_live_features import (
    LiveFeatureSnapshot,
    verify_live_features,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceAlternative,
    MidRaceMonteCarloResult,
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_mid_race_scenarios import MidRaceCheckpoint
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationError,
    SimulationDriverStatus,
    require_identifier,
)
from f1_rsai.modeling.race_simulation_events import SimulationWeather
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
    degradation_fingerprint,
    validate_finite_number,
    validate_integer,
)

BASELINE_ID = "baseline"


@dataclass(frozen=True, slots=True)
class LiveCheckpointContext:
    """Explicit caller-supplied physical state on the same session clock."""

    session: SessionIdentity

    checkpoint: MidRaceCheckpoint

    assumption_source: str

    def __post_init__(self) -> None:
        require_identifier(
            "assumption_source",
            self.assumption_source,
        )

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "session": self.session.model_dump(mode="json"),
                "checkpoint": self.checkpoint.fingerprint(),
                "assumption_source": self.assumption_source,
                "physical_state_observed": False,
            }
        )


@dataclass(frozen=True, slots=True)
class LiveStrategyPolicy:
    lookahead_laps: int = 3

    maximum_alternatives: int = 12

    maximum_checkpoint_lag_ms: int = 2_000

    minimum_expected_position_gain: float = 0.05

    maximum_deterioration_probability: float = 0.25

    maximum_finish_probability_loss: float = 0.0

    deterioration_penalty: float = 1.0

    def __post_init__(self) -> None:
        validate_integer(
            "lookahead_laps",
            self.lookahead_laps,
            minimum=1,
        )

        validate_integer(
            "maximum_alternatives",
            self.maximum_alternatives,
            minimum=1,
        )

        validate_integer(
            "maximum_checkpoint_lag_ms",
            self.maximum_checkpoint_lag_ms,
        )

        if self.lookahead_laps > 20 or self.maximum_alternatives > 100:
            raise RaceSimulationError("Live candidate search budget exceeded.")

        validate_finite_number(
            "minimum_expected_position_gain",
            self.minimum_expected_position_gain,
            minimum=0.0,
        )

        validate_finite_number(
            "maximum_deterioration_probability",
            self.maximum_deterioration_probability,
            minimum=0.0,
            maximum=1.0,
        )

        validate_finite_number(
            "maximum_finish_probability_loss",
            self.maximum_finish_probability_loss,
            minimum=0.0,
            maximum=1.0,
        )

        validate_finite_number(
            "deterioration_penalty",
            self.deterioration_penalty,
            minimum=0.0,
        )


def reconcile_live_checkpoint(
    observed: ObservedRaceState,
    circuit_id: str,
    context: LiveCheckpointContext,
    policy: LiveStrategyPolicy,
) -> tuple[str, ...]:
    """Reject disagreements rather than rewriting physical or in-flight state."""

    state = context.checkpoint.state

    race = state.vehicle.race

    if observed.configuration.session != context.session:
        raise RaceSimulationError("Live checkpoint session mismatch.")

    if circuit_id != race.configuration.circuit_id:
        raise RaceSimulationError("Live checkpoint circuit mismatch.")

    if observed.configuration.scheduled_laps != race.configuration.scheduled_laps:
        raise RaceSimulationError("Live checkpoint distance mismatch.")

    if set(observed.configuration.driver_ids) != {driver.driver_id for driver in race.drivers}:
        raise RaceSimulationError("Live checkpoint roster mismatch.")

    lag = observed.cutoff_ms - round(state.wall_clock_seconds * 1000)

    if not 0 <= lag <= policy.maximum_checkpoint_lag_ms:
        raise RaceSimulationError("Live checkpoint is future-dated or too old.")

    if state.winner_id is not None or state.race_finished:
        raise RaceSimulationError("Strategy review requires an unfinished race.")

    if any(issue.code == "unknown_driver" for issue in observed.issues):
        raise RaceSimulationError("Unrostered telemetry prevents full-field reconciliation.")

    assumptions = [
        "supplied_fuel_and_reference_pace",
        "supplied_physical_inventory_and_stop_history",
        "supplied_crossing_clock_and_in_flight_proposals",
        "asynchronous_positions_gaps_and_car_samples_not_reconstructed",
        "supplied_incident_and_restart_state",
    ]

    control = observed.control_for("session")

    if control is None or control.condition.current_value is None:
        raise RaceSimulationError("Current global race control is required.")

    if control.condition.current_value.value != race.track_condition.value:
        raise RaceSimulationError("Race-control condition disagrees with checkpoint.")

    events = context.checkpoint.schedule.events.events

    event = events[-1] if events else None

    weather = SimulationWeather.DRY if event is None else event.weather

    surface = observed.weather.surface.current_value

    if surface is None or surface.value != weather.value:
        raise RaceSimulationError("Current observed surface disagrees with checkpoint.")

    pit_closed = control.pit_lane_closed.current_value

    if control.pit_lane_closed.status in (
        ObservationStatus.CONFLICT,
        ObservationStatus.UNUSABLE,
    ):
        raise RaceSimulationError("Pit-lane status is contradictory or unusable.")

    if pit_closed is None:
        assumptions.append("supplied_pit_lane_status")

    elif pit_closed != (False if event is None else event.pit_lane_closed):
        raise RaceSimulationError("Pit-lane status disagrees with checkpoint.")

    for driver in race.drivers:
        identity = driver.driver_id

        live = observed.driver_for(identity)

        timing = live.timing.current_value

        if timing is None or timing.completed_laps != driver.completed_laps:
            raise RaceSimulationError(f"Lap progress cannot be reconciled: {identity}")

        if live.retirement.status in (
            ObservationStatus.CONFLICT,
            ObservationStatus.UNUSABLE,
        ):
            raise RaceSimulationError(f"Retirement status is inconsistent: {identity}")

        retired = live.retirement.current_value

        if retired is None:
            assumptions.append(f"supplied_retirement:{identity}")

        elif retired != (driver.status == SimulationDriverStatus.RETIRED):
            raise RaceSimulationError(f"Retirement disagrees with checkpoint: {identity}")

        if driver.status != SimulationDriverStatus.RUNNING:
            continue

        tyre = live.tyre.current_value

        physical = state.vehicle.entry_for(identity).vehicle.tyre

        if (
            tyre is None
            or tyre.compound == TyreCompound.UNKNOWN
            or tyre.compound.value != physical.compound.value
            or tyre.age_laps != physical.age_laps
        ):
            raise RaceSimulationError(f"Mounted tyre cannot be reconciled: {identity}")

        if tyre.tyre_set_id is None:
            assumptions.append(f"supplied_mounted_set_identity:{identity}")

        elif tyre.tyre_set_id != physical.set_id:
            raise RaceSimulationError(f"Mounted tyre identity disagrees: {identity}")

    return tuple(assumptions)


@dataclass(frozen=True, slots=True)
class LiveCandidateSet:
    alternatives: tuple[MidRaceAlternative, ...]

    rejected_count: int

    truncated: bool


def generate_live_candidates(
    context: LiveCheckpointContext,
    driver_id: str,
    policy: LiveStrategyPolicy,
) -> LiveCandidateSet:
    """Move or add the first uncommitted stop; retain subsequent planned stops."""

    state = context.checkpoint.state

    race = state.vehicle.race

    driver = race.driver_for(driver_id)

    if driver.status != SimulationDriverStatus.RUNNING:
        raise RaceSimulationError("Live strategy target must be running.")

    baseline = MidRaceAlternative(BASELINE_ID)

    if state.suspended_flag is not None:
        return LiveCandidateSet(
            (baseline,),
            0,
            False,
        )

    entry = state.vehicle.entry_for(driver_id)

    pending = next(
        (item for item in state.pending if item.driver_id == driver_id),
        None,
    )

    first_lap = driver.completed_laps + (1 if pending is None else 2)

    committed = tuple(stop for stop in entry.planned_stops if stop.pit_lap < first_lap)

    remaining = entry.planned_stops[len(committed) :]

    later = remaining[1:] if remaining else ()

    last_lap = min(
        first_lap + policy.lookahead_laps - 1,
        race.configuration.scheduled_laps - 1,
        (later[0].pit_lap - 1 if later else race.configuration.scheduled_laps - 1),
    )

    alternatives = [baseline]

    rejected = 0

    for lap in range(first_lap, last_lap + 1):
        for tyre in entry.inventory.available_sets:
            stops = (
                *committed,
                PlannedPitStop(
                    lap,
                    tyre.set_id,
                ),
                *later,
            )

            if stops == entry.planned_stops:
                continue

            identity = f"pit_{lap}_{tyre.set_id}"

            alternative = MidRaceAlternative(
                identity,
                CounterfactualStrategy(
                    identity,
                    driver_id,
                    stops,
                ),
            )

            try:
                alternative.apply(state)

            except TyreDegradationError:
                rejected += 1
                continue

            if len(alternatives) >= policy.maximum_alternatives:
                return LiveCandidateSet(
                    tuple(alternatives),
                    rejected,
                    True,
                )

            alternatives.append(alternative)

    return LiveCandidateSet(
        tuple(alternatives),
        rejected,
        False,
    )


@dataclass(frozen=True, slots=True)
class LiveStrategyScore:
    alternative_id: str

    expected_position: float

    expected_position_gain: float

    improvement_probability: float

    deterioration_probability: float

    finish_probability: float

    win_probability: float

    risk_adjusted_gain: float

    eligible: bool


def rank_live_alternatives(
    result: MidRaceMonteCarloResult,
    driver_id: str,
    policy: LiveStrategyPolicy,
) -> tuple[LiveStrategyScore, ...]:
    baseline = result.distribution_for(
        BASELINE_ID,
        driver_id,
    )

    scores = []

    for alternative in result.alternatives:
        identity = alternative.alternative_id

        distribution = result.distribution_for(
            identity,
            driver_id,
        )

        if identity == BASELINE_ID:
            gain = improvement = deterioration = 0.0
            eligible = True

        else:
            comparison = result.compare(
                BASELINE_ID,
                identity,
                driver_id,
            )

            gain = comparison.position_gain_statistics.mean

            improvement = comparison.improvement_probability

            deterioration = comparison.deterioration_probability

            eligible = (
                gain >= policy.minimum_expected_position_gain
                and deterioration <= policy.maximum_deterioration_probability
                and (baseline.finish_probability - distribution.finish_probability)
                <= policy.maximum_finish_probability_loss
                and (gain - policy.deterioration_penalty * deterioration) > 0.0
            )

        scores.append(
            LiveStrategyScore(
                alternative_id=identity,
                expected_position=distribution.expected_position,
                expected_position_gain=gain,
                improvement_probability=improvement,
                deterioration_probability=deterioration,
                finish_probability=distribution.finish_probability,
                win_probability=distribution.win_probability,
                risk_adjusted_gain=(gain - policy.deterioration_penalty * deterioration),
                eligible=eligible,
            )
        )

    return tuple(
        sorted(
            scores,
            key=lambda score: (
                not score.eligible,
                -score.risk_adjusted_gain,
                -score.finish_probability,
                score.alternative_id,
            ),
        )
    )


@dataclass(frozen=True, slots=True)
class LiveStrategyDecision:
    features: LiveFeatureSnapshot

    context: LiveCheckpointContext

    policy: LiveStrategyPolicy

    driver_id: str

    assumptions: tuple[str, ...]

    candidates: LiveCandidateSet

    monte_carlo: MidRaceMonteCarloResult

    ranking: tuple[LiveStrategyScore, ...]

    @property
    def recommended_alternative_id(self) -> str:
        return self.ranking[0].alternative_id

    @property
    def deployment_authorized(self) -> bool:
        return False

    def fingerprint(self) -> str:
        return degradation_fingerprint(
            {
                "version": "1.0.0",
                "features": self.features.fingerprint(),
                "context": self.context.fingerprint(),
                "policy": asdict(self.policy),
                "driver_id": self.driver_id,
                "assumptions": self.assumptions,
                "candidates": [item.fingerprint() for item in self.candidates.alternatives],
                "rejected_count": self.candidates.rejected_count,
                "search_truncated": self.candidates.truncated,
                "monte_carlo": self.monte_carlo.fingerprint(),
                "ranking": [asdict(score) for score in self.ranking],
                "deployment_authorized": False,
            }
        )


def _prepare(
    view: TelemetryView,
    features: LiveFeatureSnapshot,
    context: LiveCheckpointContext,
    driver_id: str,
    policy: LiveStrategyPolicy,
    inference: HierarchicalRaceInferenceAdapter | None,
) -> tuple[tuple[str, ...], LiveCandidateSet]:
    verify_live_features(
        view,
        features,
        inference,
    )

    assumptions = reconcile_live_checkpoint(
        features.observed,
        features.circuit_id,
        context,
        policy,
    )

    candidates = generate_live_candidates(
        context,
        driver_id,
        policy,
    )

    timing = features.observed.driver_for(driver_id).timing.current_value

    if timing is not None and timing.in_pit_lane is True:
        candidates = LiveCandidateSet(
            (MidRaceAlternative(BASELINE_ID),),
            0,
            False,
        )

        assumptions = (
            *assumptions,
            "new_stop_review_withheld_while_in_pit_lane",
        )

    return assumptions, candidates


def evaluate_live_strategy(
    view: TelemetryView,
    features: LiveFeatureSnapshot,
    context: LiveCheckpointContext,
    simulator: MidRaceMonteCarloSimulator,
    driver_id: str,
    *,
    policy: LiveStrategyPolicy | None = None,
    inference: HierarchicalRaceInferenceAdapter | None = None,
) -> LiveStrategyDecision:
    policy = policy or LiveStrategyPolicy()

    assumptions, candidates = _prepare(
        view,
        features,
        context,
        driver_id,
        policy,
        inference,
    )

    result = simulator.run(
        context.checkpoint,
        candidates.alternatives,
    )

    return LiveStrategyDecision(
        features=features,
        context=context,
        policy=policy,
        driver_id=driver_id,
        assumptions=assumptions,
        candidates=candidates,
        monte_carlo=result,
        ranking=rank_live_alternatives(
            result,
            driver_id,
            policy,
        ),
    )


def verify_live_strategy(
    view: TelemetryView,
    decision: LiveStrategyDecision,
    simulator: MidRaceMonteCarloSimulator,
    *,
    inference: HierarchicalRaceInferenceAdapter | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    assumptions, candidates = _prepare(
        view,
        decision.features,
        decision.context,
        decision.driver_id,
        decision.policy,
        inference,
    )

    if (
        assumptions != decision.assumptions
        or candidates != decision.candidates
        or decision.monte_carlo.checkpoint != decision.context.checkpoint
        or decision.monte_carlo.alternatives != candidates.alternatives
        or decision.ranking
        != rank_live_alternatives(
            decision.monte_carlo,
            decision.driver_id,
            decision.policy,
        )
    ):
        raise RaceSimulationError("Live strategy decision cannot be reproduced.")

    simulator.verify(decision.monte_carlo)

    if expected_fingerprint is not None and expected_fingerprint != decision.fingerprint():
        raise RaceSimulationError("Live strategy fingerprint mismatch.")
