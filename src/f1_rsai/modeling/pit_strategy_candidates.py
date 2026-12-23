"""Deterministic exhaustive pit strategy candidate enumeration."""

from collections.abc import Iterator
from itertools import combinations, pairwise, permutations

from f1_rsai.modeling.pit_optimization_contract import (
    PitOptimizationBudgetError,
    PitOptimizationConfig,
    PitOptimizationError,
)
from f1_rsai.modeling.pit_strategy_contract import (
    PitRaceState,
    PitStrategyPlan,
    PlannedPitStop,
    StrategyTyreInventory,
)
from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
    PitInventoryState,
    PitTyreInventoryEngine,
)


class PitStrategyCandidateGenerator:
    """Enumerate bounded physical tyre strategy plans."""

    def __init__(
        self,
        configuration: PitOptimizationConfig | None = None,
    ) -> None:
        self.configuration = configuration if configuration is not None else PitOptimizationConfig()

        if not isinstance(
            self.configuration,
            PitOptimizationConfig,
        ):
            raise PitOptimizationError("Invalid optimization configuration.")

    def _remount_sequences(
        self,
        state: PitInventoryState,
        laps: tuple[int, ...],
        engine: PitTyreInventoryEngine,
    ) -> Iterator[tuple[str, ...]]:
        if not laps:
            yield ()
            return

        for tyre in state.inventory.available_sets:
            transition = engine.pit(
                state,
                pit_lap=laps[0],
                replacement_set_id=tyre.set_id,
            )

            for remaining in self._remount_sequences(
                transition.after,
                laps[1:],
                engine,
            ):
                yield (tyre.set_id, *remaining)

    def generate(
        self,
        race_state: PitRaceState,
        inventory: StrategyTyreInventory,
    ) -> Iterator[PitStrategyPlan]:
        """Generate all structurally valid candidates within the search scope."""

        if not isinstance(race_state, PitRaceState):
            raise PitOptimizationError("Invalid race state.")

        if not isinstance(inventory, StrategyTyreInventory):
            raise PitOptimizationError("Invalid tyre inventory.")

        if any(tyre.set_id == race_state.current_tyre.set_id for tyre in inventory.sets):
            raise PitOptimizationError("Mounted tyre set must not appear in future inventory.")

        config = self.configuration

        first_lap = max(
            race_state.completed_laps + 1,
            config.minimum_pit_lap,
        )

        last_lap = min(
            race_state.scheduled_laps - 1,
            config.maximum_pit_lap,
        )

        pit_laps = tuple(range(first_lap, last_lap + 1))

        tyre_ids = tuple(tyre.set_id for tyre in inventory.available_sets)

        generated = 0

        maximum_stops = min(
            config.maximum_stops,
            len(pit_laps),
            config.maximum_stops if config.allow_remounting else len(tyre_ids),
        )

        for stop_count in range(
            config.minimum_stops,
            maximum_stops + 1,
        ):
            for selected_laps in combinations(
                pit_laps,
                stop_count,
            ):
                if any(
                    right - left < config.minimum_stop_spacing_laps
                    for left, right in pairwise(selected_laps)
                ):
                    continue

                sequences: Iterator[tuple[str, ...]]

                if config.allow_remounting:
                    sequences = self._remount_sequences(
                        PitInventoryState(race_state, inventory),
                        selected_laps,
                        PitTyreInventoryEngine(
                            PitInventoryPolicy(
                                allow_remounting=True,
                                maximum_remount_age_laps=config.maximum_remount_age_laps,
                            )
                        ),
                    )
                else:
                    sequences = permutations(tyre_ids, stop_count)

                for selected_sets in sequences:
                    generated += 1

                    if generated > config.maximum_candidates:
                        raise PitOptimizationBudgetError(
                            "Candidate budget exceeded; " "exhaustive search is incomplete."
                        )

                    stops = tuple(
                        PlannedPitStop(lap, set_id)
                        for lap, set_id in zip(
                            selected_laps,
                            selected_sets,
                            strict=True,
                        )
                    )

                    yield PitStrategyPlan(
                        race_state=race_state,
                        inventory=inventory,
                        stops=stops,
                        allow_remounting=config.allow_remounting,
                        maximum_remount_age_laps=config.maximum_remount_age_laps,
                    )
