"""Integrate opponent pit events into traffic opportunity assessment."""

from pathlib import Path

ROOT = Path("src/f1_rsai/modeling")
pending: dict[Path, str] = {}


def update(filename: str, old: str, new: str) -> None:
    path = ROOT / filename

    source = pending.get(
        path,
        path.read_text(encoding="utf-8"),
    )

    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source structure in {filename}: {old!r}")

    pending[path] = source.replace(old, new, 1)


contract = "pit_traffic_contract.py"

update(
    contract,
    "    passage_times_seconds: tuple[float, ...]",
    """    passage_times_seconds: tuple[float, ...]
    pit_laps: tuple[int, ...] = ()""",
)

update(
    contract,
    "    @property\n    def last_lap(self) -> int:",
    """        if not isinstance(self.pit_laps, tuple):
            raise PitTrafficError("Opponent pit laps must be a tuple.")

        for race_lap in self.pit_laps:
            validate_integer("opponent_pit_lap", race_lap, minimum=1)

            if not self.first_lap < race_lap <= self.last_lap:
                raise PitTrafficError(
                    "Opponent pit event is outside the forecast horizon."
                )

        if self.pit_laps != tuple(sorted(set(self.pit_laps))):
            raise PitTrafficError(
                "Opponent pit laps must be unique and ordered."
            )

    def pits_on(self, race_lap: int) -> bool:
        validate_integer("race_lap", race_lap, minimum=1)
        self.passage_at(race_lap)
        return race_lap in self.pit_laps

    @property
    def last_lap(self) -> int:""",
)

update(
    contract,
    '            "first_lap": self.first_lap,',
    """            "first_lap": self.first_lap,
            "pit_laps": list(self.pit_laps),""",
)

overtaking = "pit_overtaking.py"

update(
    overtaking,
    '    PIT_AFFECTED = "pit_affected"',
    '''    PIT_AFFECTED = "pit_affected"
    TIMING_TIE = "timing_tie"''',
)

update(
    overtaking,
    """    subject_pitted: bool
    configuration: PitOvertakingConfig""",
    """    subject_pitted: bool
    configuration: PitOvertakingConfig
    opponent_pitted: bool = False""",
)

update(
    overtaking,
    '            raise PitTrafficError("Invalid pit-stop indicator.")',
    """            raise PitTrafficError("Invalid pit-stop indicator.")

        if not isinstance(self.opponent_pitted, bool):
            raise PitTrafficError("Invalid opponent pit-stop indicator.")

    @property
    def pit_affected(self) -> bool:
        return self.subject_pitted or self.opponent_pitted""",
)

update(
    overtaking,
    """        if self.subject_pitted:
            return PitOpponentTrend.PIT_AFFECTED""",
    """        if self.pit_affected:
            return PitOpponentTrend.PIT_AFFECTED

        if self.start_gap_seconds == 0 or self.end_gap_seconds == 0:
            return PitOpponentTrend.TIMING_TIE""",
)

update(
    overtaking,
    "            not self.subject_pitted",
    "            not self.pit_affected",
)

update(
    overtaking,
    """        if self.subject_pitted:
            return None""",
    """        if self.pit_affected:
            return None""",
)

update(
    overtaking,
    '            "subject_pitted": self.subject_pitted,',
    """            "subject_pitted": self.subject_pitted,
            "opponent_pitted": self.opponent_pitted,
            "pit_affected": self.pit_affected,""",
)

update(
    overtaking,
    "                    subject_pitted=lap.rejoin_gap is not None,",
    """                    subject_pitted=lap.rejoin_gap is not None,
                    opponent_pitted=opponent.pits_on(lap.race_lap),""",
)

# Match the expression independently of Black's line wrapping.
update(
    overtaking,
    "if assessment.subject_pitted",
    "if assessment.pit_affected",
)

update(
    overtaking,
    '            "opponent_pit_events_identified": False,',
    """            "declared_opponent_pit_events_used": True,
            "opponent_pit_events_identified": False,
            "opponent_pit_event_completeness_verified": False,""",
)

# Validate every modified source before writing any files.
for path, source in pending.items():
    compile(source, str(path), "exec")

for path, source in pending.items():
    path.write_text(source, encoding="utf-8")
    print(f"Updated: {path}")

print("Opponent pit-event integration completed.")
