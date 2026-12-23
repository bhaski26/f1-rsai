"""Guarded signed pit-loss and normalization integration upgrade."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELING = ROOT / "src" / "f1_rsai" / "modeling"
TESTS = ROOT / "tests" / "modeling"


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one replacement target, found {count}: " f"{old[:150]}"
        )

    return source.replace(old, new, 1)


def upgrade_timing(source: str) -> str:
    return replace_once(
        source,
        """        for name, value in (
            ("pit_loss_seconds", self.pit_loss_seconds),
            ("warmup_loss_seconds", self.warmup_loss_seconds),
            ("traffic_loss_seconds", self.traffic_loss_seconds),
        ):""",
        """        validate_finite_number(
            "pit_loss_seconds",
            self.pit_loss_seconds,
        )

        for name, value in (
            ("warmup_loss_seconds", self.warmup_loss_seconds),
            ("traffic_loss_seconds", self.traffic_loss_seconds),
        ):""",
    )


def upgrade_timing_tests(source: str) -> str:
    source = replace_once(
        source,
        '        {"pit_loss_seconds": -1.0},',
        """        {"pit_loss_seconds": float("nan")},
        {"pit_loss_seconds": float("inf")},
        {"pit_loss_seconds": float("-inf")},
        {"pit_loss_seconds": -90.0},
        {"pit_loss_seconds": -91.0},""",
    )

    return source


def upgrade_pace(source: str) -> str:
    source = replace_once(
        source,
        "from dataclasses import dataclass",
        """from dataclasses import dataclass
from math import isclose

from f1_rsai.modeling.pit_compound_normalization import (
    PitCompoundNormalizer,
    PitCompoundPaceChange,
    PitCompoundState,
)""",
    )

    source = replace_once(
        source,
        "    reference_translation: PitOffsetReferenceResult | None = None",
        """    reference_translation: PitOffsetReferenceResult | None = None
    normalized_change: PitCompoundPaceChange | None = None""",
    )

    source = replace_once(
        source,
        """        elapsed_laps = self.race_lap - self.anchor.race_lap""",
        """        if self.normalized_change is not None:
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

        elapsed_laps = self.race_lap - self.anchor.race_lap""",
    )

    source = replace_once(
        source,
        '            "reference_translation_fingerprint": (',
        """            "normalized_change_fingerprint": (
                None
                if self.normalized_change is None
                else self.normalized_change.fingerprint()
            ),
            "reference_translation_fingerprint": (""",
    )

    source = replace_once(
        source,
        """        self.anchor_prediction = self._predict_tyre(""",
        """        self.normalizer = PitCompoundNormalizer(
            inference,
            offsets=offsets,
        )

        self.anchor_prediction = self._predict_tyre(""",
    )

    source = replace_once(
        source,
        """        elapsed_laps = race_lap - self.anchor.race_lap""",
        """        normalized_change = self.normalizer.compare(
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

        elapsed_laps = race_lap - self.anchor.race_lap""",
    )

    source = replace_once(
        source,
        "            reference_translation=translation,",
        """            reference_translation=translation,
            normalized_change=normalized_change,""",
    )

    return source


def main() -> None:
    transformations = (
        (
            MODELING / "pit_stop_timing.py",
            upgrade_timing,
        ),
        (
            TESTS / "test_pit_stop_timing.py",
            upgrade_timing_tests,
        ),
        (
            MODELING / "pit_lap_pace.py",
            upgrade_pace,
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

    print("Phase 6.6D guarded upgrade applied.")


if __name__ == "__main__":
    main()
