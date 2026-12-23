"""Guarded Phase 6.6B integration upgrade."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELING = ROOT / "src" / "f1_rsai" / "modeling"


def replace_once(
    source: str,
    old: str,
    new: str,
) -> str:
    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one replacement target; found {count}: " f"{old[:120]}"
        )

    return source.replace(old, new, 1)


def upgrade_pace(source: str) -> str:
    source = replace_once(
        source,
        "from dataclasses import dataclass",
        """from dataclasses import dataclass

from f1_rsai.modeling.pit_offset_reference import (
    PitOffsetReferenceResult,
    PitOffsetReferenceTranslator,
)""",
    )

    source = replace_once(
        source,
        """    lap_time_seconds: float

    def __post_init__""",
        """    lap_time_seconds: float
    reference_translation: PitOffsetReferenceResult | None = None

    def __post_init__""",
    )

    source = replace_once(
        source,
        """        if baseline_compound is scenario_compound:
            expected_compound = 0.0""",
        """        if baseline_compound is scenario_compound:
            if self.reference_translation is not None:
                raise PitRaceTimeError("Unexpected same-compound translation.")

            expected_compound = 0.0""",
    )

    source = replace_once(
        source,
        """            if self.offsets.configuration.reference_age_laps != REFERENCE_AGE_LAPS:
                raise PitRaceTimeError("Compound offset reference mismatch.")

            expected_compound = self.offsets.difference(
                baseline_compound,
                scenario_compound,
            )""",
        """            if self.offsets.configuration.reference_age_laps == REFERENCE_AGE_LAPS:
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

                expected_compound = translation.translated_difference_seconds""",
    )

    source = replace_once(
        source,
        """            "race_lap": self.race_lap,""",
        """            "reference_translation_fingerprint": (
                None
                if self.reference_translation is None
                else self.reference_translation.fingerprint()
            ),
            "race_lap": self.race_lap,""",
    )

    source = replace_once(
        source,
        """            if offsets.configuration.reference_age_laps != REFERENCE_AGE_LAPS:
                raise PitRaceTimeError("Compound offsets must use reference age one.")""",
        """        self.translator = (
            None
            if offsets is None
            else PitOffsetReferenceTranslator(inference, offsets)
        )""",
    )

    source = replace_once(
        source,
        """        if tyre.compound is self.anchor_compound:
            compound_change = 0.0""",
        """        translation: PitOffsetReferenceResult | None = None

        if tyre.compound is self.anchor_compound:
            compound_change = 0.0""",
    )

    source = replace_once(
        source,
        """            compound_change = self.offsets.difference(
                self.anchor_compound,
                tyre.compound,
            )""",
        """            if self.translator is None:
                raise PitRaceTimeError("Compound offset translator unavailable.")

            normalized = self.translator.translate(
                self.anchor_compound,
                tyre.compound,
                driver_id=self.anchor.driver_id,
                circuit_id=self.anchor.circuit_id,
            )

            compound_change = normalized.translated_difference_seconds

            if self.offsets.configuration.reference_age_laps != REFERENCE_AGE_LAPS:
                translation = normalized""",
    )

    source = replace_once(
        source,
        """            lap_time_seconds=pace,
        )""",
        """            lap_time_seconds=pace,
            reference_translation=translation,
        )""",
    )

    return source


def upgrade_optimizer(source: str) -> str:
    source = replace_once(
        source,
        "from dataclasses import dataclass",
        """from dataclasses import dataclass

from f1_rsai.modeling.pit_offset_reference import PitOffsetDomainError""",
    )

    source = replace_once(
        source,
        "except TyreHierarchyDomainError as error:",
        "except (TyreHierarchyDomainError, PitOffsetDomainError) as error:",
    )

    return source


def main() -> None:
    transformations = (
        (
            MODELING / "pit_lap_pace.py",
            upgrade_pace,
        ),
        (
            MODELING / "pit_strategy_optimizer.py",
            upgrade_optimizer,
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

    print("Phase 6.6B integration upgrade applied.")


if __name__ == "__main__":
    main()
