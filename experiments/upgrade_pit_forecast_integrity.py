"""Guarded forecast integrity corrections for Phase 6.6C."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELING = ROOT / "src" / "f1_rsai" / "modeling"


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)

    if count != 1:
        raise RuntimeError(f"Expected one replacement target, found {count}: " f"{old[:120]}")

    return source.replace(old, new, 1)


def upgrade_race_time(source: str) -> str:
    source = replace_once(
        source,
        """        race = self.plan.race_state

        expected_laps""",
        """        race = self.plan.race_state

        if race.track_condition is not PitTrackCondition.GREEN:
            raise PitRaceTimeError(
                "Race-time result requires a green-flag race state."
            )

        for loss in self.pit_losses:
            if loss.request.condition is not PitTrackCondition.GREEN:
                raise PitRaceTimeError(
                    "Non-green pit loss in green-flag forecast."
                )

            if loss.request.additional_delay_seconds != 0.0:
                raise PitRaceTimeError(
                    "Unexpected additional pit delay."
                )

        expected_laps""",
    )

    source = replace_once(
        source,
        """        if condition is not PitTrackCondition.GREEN:""",
        """        if (
            condition is not PitTrackCondition.GREEN
            or race.track_condition is not PitTrackCondition.GREEN
        ):""",
    )

    return source


def upgrade_lap_pace(source: str) -> str:
    source = replace_once(
        source,
        """    PitOffsetReferenceResult,""",
        """    PitOffsetDomainError,
    PitOffsetReferenceResult,""",
    )

    source = replace_once(
        source,
        """                raise PitRaceTimeError("Cross-compound forecasting requires offsets.")""",
        """                raise PitOffsetDomainError(
                    "Cross-compound forecasting requires offsets."
                )""",
    )

    return source


def main() -> None:
    transformations = (
        (
            MODELING / "pit_race_time.py",
            upgrade_race_time,
        ),
        (
            MODELING / "pit_lap_pace.py",
            upgrade_lap_pace,
        ),
    )

    prepared: list[tuple[Path, str]] = []

    for path, transform in transformations:
        original = path.read_text(encoding="utf-8")
        updated = transform(original)

        compile(updated, str(path), "exec")
        prepared.append((path, updated))

    for path, updated in prepared:
        path.write_text(updated, encoding="utf-8")
        print(f"Updated: {path.relative_to(ROOT)}")

    print("Forecast integrity upgrade applied.")


if __name__ == "__main__":
    main()
