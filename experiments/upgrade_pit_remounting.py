"""Integrate physical tyre remounting into strategy optimization."""

from pathlib import Path
from textwrap import dedent

ROOT = Path("src/f1_rsai/modeling")
pending: dict[Path, str] = {}


def update(filename: str, old: str, new: str) -> None:
    path = ROOT / filename
    source = pending.get(path, path.read_text(encoding="utf-8"))

    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source structure in {filename}: {old!r}")

    pending[path] = source.replace(old, new, 1)


contract = "pit_strategy_contract.py"

update(
    contract,
    "from dataclasses import dataclass",
    "from dataclasses import dataclass, replace",
)

update(
    contract,
    "    objective: PitStrategyObjective = PitStrategyObjective.MINIMUM_RACE_TIME",
    """    objective: PitStrategyObjective = PitStrategyObjective.MINIMUM_RACE_TIME
    allow_remounting: bool = False
    maximum_remount_age_laps: int = 40""",
)

update(
    contract,
    "        previous_lap = self.race_state.completed_laps",
    """        if not isinstance(self.allow_remounting, bool):
            raise PitStrategyError("Invalid remounting policy.")

        validate_integer(
            "maximum_remount_age_laps",
            self.maximum_remount_age_laps,
            minimum=1,
        )

        if self.allow_remounting:
            self.replacement_tyres()
            return

        previous_lap = self.race_state.completed_laps""",
)

update(
    contract,
    "    @property\n    def future_pit_stops(self) -> int:",
    dedent('''
        def replacement_tyres(self) -> tuple[StrategyTyreSet, ...]:
            """Resolve physical replacement sets at their actual mounting ages."""
            if not self.allow_remounting:
                return tuple(
                    self.inventory.set_for(stop.tyre_set_id)
                    for stop in self.stops
                )

            from f1_rsai.modeling.pit_tyre_inventory import (
                PitInventoryPolicy,
                PitInventoryState,
                PitTyreInventoryEngine,
            )

            engine = PitTyreInventoryEngine(
                PitInventoryPolicy(
                    allow_remounting=True,
                    maximum_remount_age_laps=self.maximum_remount_age_laps,
                )
            )

            state = PitInventoryState(self.race_state, self.inventory)
            replacements: list[StrategyTyreSet] = []

            for stop in self.stops:
                if not isinstance(stop, PlannedPitStop):
                    raise PitStrategyError("Invalid planned pit stop.")

                transition = engine.pit(
                    state,
                    pit_lap=stop.pit_lap,
                    replacement_set_id=stop.tyre_set_id,
                )

                replacements.append(
                    replace(transition.mounted_tyre, available=True)
                )
                state = transition.after

            return tuple(replacements)
        ''').strip("\n").replace("\n", "\n    ").join(["    ", "\n\n"])
    + "    @property\n    def future_pit_stops(self) -> int:",
)

update(
    contract,
    """        for stop in self.stops:
            compounds.add(self.inventory.set_for(stop.tyre_set_id).compound)""",
    """        for tyre in self.replacement_tyres():
            compounds.add(tyre.compound)""",
)

update(
    contract,
    '            "objective": self.objective.value,',
    """            "objective": self.objective.value,
            "allow_remounting": self.allow_remounting,
            "maximum_remount_age_laps": self.maximum_remount_age_laps,""",
)

stints = "pit_strategy_stints.py"

update(
    stints,
    "    for stop in plan.stops:",
    """    for stop, replacement in zip(
        plan.stops,
        plan.replacement_tyres(),
        strict=True,
    ):""",
)

update(
    stints,
    "        tyre = plan.inventory.set_for(stop.tyre_set_id)",
    "        tyre = replacement",
)

config = "pit_optimization_contract.py"

update(
    config,
    "    top_k: int = 10",
    """    top_k: int = 10
    allow_remounting: bool = False
    maximum_remount_age_laps: int = 40""",
)

update(
    config,
    "        for name, value, minimum in (",
    """        if not isinstance(self.allow_remounting, bool):
            raise PitOptimizationError("Invalid remounting policy.")

        for name, value, minimum in (
            ("maximum_remount_age_laps", self.maximum_remount_age_laps, 1),""",
)

update(
    config,
    '            "top_k": self.top_k,',
    """            "top_k": self.top_k,
            "allow_remounting": self.allow_remounting,
            "maximum_remount_age_laps": self.maximum_remount_age_laps,""",
)

candidate = "pit_strategy_candidates.py"

update(
    candidate,
    "from itertools import combinations, pairwise, permutations",
    """from itertools import combinations, pairwise, permutations

from f1_rsai.modeling.pit_tyre_inventory import (
    PitInventoryPolicy,
    PitInventoryState,
    PitTyreInventoryEngine,
)""",
)

update(
    candidate,
    '"""Enumerate bounded non-remounting strategy plans."""',
    '"""Enumerate bounded physical tyre strategy plans."""',
)

update(
    candidate,
    "    def generate(",
    """    def _remount_sequences(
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

    def generate(""",
)

update(
    candidate,
    "            len(tyre_ids),",
    """            config.maximum_stops if config.allow_remounting else len(tyre_ids),""",
)

update(
    candidate,
    """                for selected_sets in permutations(
                    tyre_ids,
                    stop_count,
                ):""",
    """                sequences: Iterator[tuple[str, ...]]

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

                for selected_sets in sequences:""",
)

update(
    candidate,
    "                        stops=stops,",
    """                        stops=stops,
                        allow_remounting=config.allow_remounting,
                        maximum_remount_age_laps=config.maximum_remount_age_laps,""",
)

for path, source in pending.items():
    compile(source, str(path), "exec")

for path, source in pending.items():
    path.write_text(source, encoding="utf-8")
    print(f"Updated: {path}")

print("Physical tyre remounting migration completed.")
