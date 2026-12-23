"""Strengthen dynamic strategy evaluation and transition provenance."""

from pathlib import Path


def replace_once(
    source: str,
    old: str,
    new: str,
) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source structure: {old!r}")

    return source.replace(old, new, 1)


def main() -> None:
    root = Path("src/f1_rsai/modeling")

    replanning_path = root / "pit_dynamic_replanning.py"
    state_path = root / "pit_dynamic_state.py"

    replanning = replanning_path.read_text(encoding="utf-8")

    state = state_path.read_text(encoding="utf-8")

    replanning = replace_once(
        replanning,
        "incumbent = self.incumbent_evaluator(continuation)",
        """incumbent = self.incumbent_evaluator(continuation)

                if (
                    incumbent is not None
                    and incumbent.plan != continuation
                ):
                    raise PitDynamicStateError(
                        "Incumbent evaluator returned a different strategy."
                    )""",
    )

    state = replace_once(
        state,
        '"update": self.update.payload(),',
        """"update": self.update.payload(),
            "inventory_policy": {
                "allow_remounting": self.policy.allow_remounting,
                "maximum_remount_age_laps": (
                    self.policy.maximum_remount_age_laps
                ),
            },""",
    )

    updates = (
        (replanning_path, replanning),
        (state_path, state),
    )

    for path, source in updates:
        compile(source, str(path), "exec")

    for path, source in updates:
        path.write_text(
            source,
            encoding="utf-8",
        )

        print(f"Updated: {path}")

    print("Dynamic integrity safeguards installed.")


if __name__ == "__main__":
    main()
