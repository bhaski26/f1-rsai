"""Build provenance-preserving circuit mappings from canonical metadata."""

import re
import unicodedata

from f1_rsai.data.canonical_race import SessionType
from f1_rsai.data.canonical_race_dataset import (
    CanonicalMultiRaceDataset,
)
from f1_rsai.data.canonical_race_store import (
    canonical_multi_race_fingerprint,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationError,
)
from f1_rsai.modeling.tyre_hierarchical_contract import (
    TyreCircuitInventory,
    TyreRaceCircuit,
)

CIRCUIT_NAME_PREFIX = "canonical_name:"
UNRESOLVED_CIRCUIT_PREFIX = "unresolved_race:"


def normalize_circuit_name(name: str) -> str:
    """Normalize a canonical circuit name deterministically."""

    if not isinstance(name, str):
        raise TyreDegradationError("Circuit name must be a string.")

    normalized = unicodedata.normalize(
        "NFKC",
        name,
    ).casefold()

    normalized = re.sub(
        r"[\W_]+",
        "_",
        normalized,
    ).strip("_")

    if not normalized:
        raise TyreDegradationError("Circuit name cannot be normalized.")

    return normalized


def resolve_circuit_identifier(
    *,
    circuit_id: str | None,
    circuit_name: str | None,
    season: int,
    round_number: int,
) -> str:
    """Resolve circuit identity without fabricating provider metadata."""

    if circuit_id is not None and circuit_id.strip():
        identifier = circuit_id.strip()

        if identifier.startswith(
            (
                CIRCUIT_NAME_PREFIX,
                UNRESOLVED_CIRCUIT_PREFIX,
            )
        ):
            raise TyreDegradationError("Canonical circuit ID uses a reserved namespace.")

        return identifier

    if circuit_name is not None and circuit_name.strip():
        try:
            normalized = normalize_circuit_name(circuit_name)
        except TyreDegradationError:
            pass
        else:
            return CIRCUIT_NAME_PREFIX + normalized

    # This identifies an unresolved race, not a physical circuit.
    # Different races must never share this fallback identifier.
    return f"{UNRESOLVED_CIRCUIT_PREFIX}" f"{season}:{round_number}"


def build_tyre_circuit_inventory(
    dataset: CanonicalMultiRaceDataset,
) -> TyreCircuitInventory:
    """Build deterministic circuit mappings without changing source data."""

    races: list[TyreRaceCircuit] = []

    for race in dataset.races:
        if race.session.session_type != SessionType.RACE:
            raise TyreDegradationError("Circuit inventory requires race sessions.")

        identity = race.session.race

        circuit_id = resolve_circuit_identifier(
            circuit_id=race.metadata.circuit_id,
            circuit_name=race.metadata.circuit_name,
            season=identity.season,
            round_number=identity.round_number,
        )

        races.append(
            TyreRaceCircuit(
                season=identity.season,
                round_number=identity.round_number,
                circuit_id=circuit_id,
            )
        )

    return TyreCircuitInventory(
        source_dataset_fingerprint=(canonical_multi_race_fingerprint(dataset)),
        races=tuple(
            sorted(
                races,
                key=lambda item: item.race_key,
            )
        ),
    )
