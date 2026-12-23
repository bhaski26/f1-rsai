"""Bind deterministic factory evaluations to their originating snapshot."""

from pathlib import Path


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source structure: {old!r}")

    return source.replace(old, new, 1)


def main() -> None:
    path = Path("src/f1_rsai/modeling/pit_dynamic_forecast_factory.py")

    source = path.read_text(encoding="utf-8")

    source = replace_once(
        source,
        "from dataclasses import dataclass",
        """from dataclasses import dataclass

from f1_rsai.modeling.pit_dynamic_state import PitRaceSnapshot
from f1_rsai.modeling.pit_strategy_contract import PitStrategyPlan
from f1_rsai.modeling.pit_dynamic_replanning import PitReplanningCandidate""",
    )

    source = (
        replace_once(
            source,
            "return adapter.replanner(configuration)",
            """def best(
            snapshot: PitRaceSnapshot,
        ) -> PitReplanningCandidate | None:
            if snapshot != context.snapshot:
                raise PitDynamicStateError(
                    "Deterministic factory cannot reuse a stale snapshot."
                )

            return adapter.best(snapshot)

        def evaluate(
            plan: PitStrategyPlan,
        ) -> PitReplanningCandidate | None:
            if (
                plan.race_state != context.snapshot.race_state
                or plan.inventory != context.snapshot.inventory
            ):
                raise PitDynamicStateError(
                    "Deterministic candidate belongs to a stale snapshot."
                )

            return adapter.evaluate(plan)

        return PitDynamicReplanner(
            best,
            evaluate,
            self.context_fingerprint(context),
            configuration,
        )""",
        )
        if source.count("return adapter.replanner(configuration)") == 1
        else (
            source.replace(
                "return adapter.replanner(configuration)",
                """def best(
            snapshot: PitRaceSnapshot,
        ) -> PitReplanningCandidate | None:
            if snapshot != context.snapshot:
                raise PitDynamicStateError(
                    "Deterministic factory cannot reuse a stale snapshot."
                )

            return adapter.best(snapshot)

        def evaluate(
            plan: PitStrategyPlan,
        ) -> PitReplanningCandidate | None:
            if (
                plan.race_state != context.snapshot.race_state
                or plan.inventory != context.snapshot.inventory
            ):
                raise PitDynamicStateError(
                    "Deterministic candidate belongs to a stale snapshot."
                )

            return adapter.evaluate(plan)

        return PitDynamicReplanner(
            best,
            evaluate,
            self.context_fingerprint(context),
            configuration,
        )""",
                1,
            )
        )
    )

    compile(source, str(path), "exec")

    path.write_text(source, encoding="utf-8")

    print("Deterministic factory snapshot protection installed.")


if __name__ == "__main__":
    main()
