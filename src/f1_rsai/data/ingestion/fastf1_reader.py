from __future__ import annotations

from datetime import datetime
from pathlib import Path

from f1_rsai.data.clients.fastf1 import (
    FastF1SessionData,
    FastF1SessionRequest,
)
from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawValidator,
)


class FastF1SnapshotReadError(RuntimeError):
    """Raised when a validated snapshot cannot be loaded."""


class FastF1SnapshotReader:
    """Reconstruct historical session data from validated snapshots."""

    def __init__(self) -> None:
        self.validator = FastF1RawValidator()

    def read(
        self,
        acquisition_dir: Path | str,
    ) -> FastF1SessionData:
        """Validate and load a historical session snapshot."""

        acquisition_dir = Path(acquisition_dir)

        try:
            validated = self.validator.validate_and_load(acquisition_dir)

            manifest = validated.manifest
            tables = validated.tables

            return FastF1SessionData(
                request=FastF1SessionRequest(
                    season=manifest["season"],
                    round=manifest["round"],
                ),
                event_name=manifest["event_name"],
                session_name=manifest["session_name"],
                session_date=datetime.fromisoformat(manifest["session_date"]),
                retrieved_at=datetime.fromisoformat(manifest["retrieved_at"]),
                provider_version=manifest["provider_version"],
                laps=tables["laps"],
                weather=tables["weather"],
                race_control_messages=tables["race_control_messages"],
                results=tables["results"],
            )

        except Exception as exc:
            raise FastF1SnapshotReadError(
                f"Unable to load FastF1 snapshot: " f"{acquisition_dir}"
            ) from exc
