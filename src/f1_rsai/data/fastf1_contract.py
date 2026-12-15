from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import pandas as pd

FASTF1_REQUIRED_COLUMNS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "laps": frozenset(
            {
                "Driver",
                "DriverNumber",
                "LapNumber",
                "LapTime",
                "Time",
                "Stint",
                "Compound",
                "TyreLife",
                "FreshTyre",
                "PitInTime",
                "PitOutTime",
                "TrackStatus",
                "Position",
                "IsAccurate",
                "FastF1Generated",
                "Deleted",
            }
        ),
        "weather": frozenset(
            {
                "Time",
                "AirTemp",
                "TrackTemp",
                "Humidity",
                "Pressure",
                "Rainfall",
                "WindDirection",
                "WindSpeed",
            }
        ),
        "race_control_messages": frozenset(
            {
                "Time",
                "Category",
                "Message",
            }
        ),
        "results": frozenset(
            {
                "DriverNumber",
                "DriverId",
                "Abbreviation",
                "TeamName",
            }
        ),
    }
)


class FastF1ContractError(ValueError):
    """Raised when provider data violates the shared contract."""


def validate_fastf1_table(
    name: str,
    table: pd.DataFrame,
) -> None:
    """Validate the structural contract of a provider table."""

    if name not in FASTF1_REQUIRED_COLUMNS:
        raise FastF1ContractError(f"Unknown FastF1 table: {name}")

    if not isinstance(table, pd.DataFrame):
        raise FastF1ContractError(f"{name} must be a pandas DataFrame.")

    if table.empty:
        raise FastF1ContractError(f"{name} contains no records.")

    if not table.columns.is_unique:
        raise FastF1ContractError(f"{name} contains duplicate columns.")

    if not all(isinstance(column, str) for column in table.columns):
        raise FastF1ContractError(f"{name} column names must be strings.")

    missing = FASTF1_REQUIRED_COLUMNS[name].difference(table.columns)

    if missing:
        raise FastF1ContractError(
            f"{name} is missing required columns: " + ", ".join(sorted(missing))
        )
