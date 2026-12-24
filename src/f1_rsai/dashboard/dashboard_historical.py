"""Read-only historical Formula 1 race catalog, replay, and counterfactual API."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import median
from threading import Lock
from typing import Any

from f1_rsai.dashboard.dashboard_archive import (
    DEFAULT_MAX_RESIDENT_DATASETS,
    DEFAULT_MAX_RESIDENT_ENCODED_BYTES,
    ArchiveStatistics,
    HistoricalArchiveIndex,
)
from f1_rsai.dashboard.dashboard_cache import CacheStatistics, SingleFlightCache
from f1_rsai.dashboard.dashboard_contract import DashboardError
from f1_rsai.data.canonical_race import TyreCompound
from f1_rsai.data.canonical_race_dataset import CanonicalRaceDataset
from f1_rsai.data.telemetry_contract import (
    TelemetryEnvelope,
    TelemetryRaceControl,
    TelemetrySourceMode,
    TelemetrySurface,
    TelemetryTiming,
    TelemetryTrackCondition,
    TelemetryTyreObservation,
    TelemetryWeather,
    telemetry_fingerprint,
)
from f1_rsai.data.telemetry_replay import (
    HistoricalReplayPolicy,
    HistoricalTelemetryReplay,
    build_canonical_replay,
    milliseconds,
)
from f1_rsai.data.telemetry_state_contract import ObservedRaceConfiguration
from f1_rsai.data.telemetry_state_reconstruction import reconstruct_observed_state
from f1_rsai.data.telemetry_stream import TelemetryJournal
from f1_rsai.modeling.pit_loss_contract import (
    PitLossCircuitProfile,
    PitLossComponents,
    PitLossConditionProfile,
)
from f1_rsai.modeling.pit_loss_model import PitLossModel
from f1_rsai.modeling.pit_strategy_contract import (
    PitTrackCondition,
    StrategyTyreInventory,
    StrategyTyreSet,
)
from f1_rsai.modeling.race_event_simulation import EventSimulationEngine
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_live_features import build_live_features
from f1_rsai.modeling.race_live_strategy import (
    LiveCheckpointContext,
    LiveStrategyPolicy,
    evaluate_live_strategy,
)
from f1_rsai.modeling.race_mid_race_monte_carlo import MidRaceMonteCarloSimulator
from f1_rsai.modeling.race_mid_race_scenarios import (
    MidRaceCheckpoint,
    MidRaceScenarioConfig,
)
from f1_rsai.modeling.race_monte_carlo import MonteCarloConfig
from f1_rsai.modeling.race_simulation_contract import (
    RaceSimulationConfig,
    RaceSimulationState,
    SimulationDriverState,
)
from f1_rsai.modeling.race_simulation_events import (
    SimulationEventConfig,
    SimulationEventSchedule,
    SimulationRaceEvent,
    SimulationWeather,
)
from f1_rsai.modeling.race_simulation_tyre import SimulationTyreSet
from f1_rsai.modeling.race_strategy_explanation import explain_live_strategy
from f1_rsai.modeling.race_strategy_reporting import build_strategy_report
from f1_rsai.modeling.race_strategy_sensitivity import (
    RiskPolicyCase,
    ScenarioStressCase,
    evaluate_strategy_sensitivity,
)
from f1_rsai.modeling.race_timed_contract import TimedRaceSchedule
from f1_rsai.modeling.race_timed_simulation import TimedRaceEngine
from f1_rsai.modeling.race_vehicle_dynamics import (
    SimulationCompoundProfile,
    SimulationVehicleConfig,
    SimulationVehicleState,
)
from f1_rsai.modeling.race_vehicle_simulation import (
    SimulationVehicleEntry,
    VehicleSimulationEngine,
    VehicleSimulationState,
)
from f1_rsai.modeling.race_weather_vehicle_model import WeatherCapableVehicleModel
from f1_rsai.modeling.tyre_degradation_contract import TyreDegradationCompound

DEFAULT_REPLAY_POLICY = HistoricalReplayPolicy(
    lap_delay_ms=1_500,
    tyre_delay_ms=2_000,
    weather_delay_ms=5_000,
    control_delay_ms=1_000,
)

COUNTERFACTUAL_MAX_DRIVERS = 4


def default_canonical_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "processed" / "fastf1" / "canonical"


class HistoricalRaceLibrary:
    """Validated read-only discovery and query service for canonical historical races."""

    def __init__(
        self,
        canonical_dir: Path | None = None,
        *,
        max_resident_datasets: int = (DEFAULT_MAX_RESIDENT_DATASETS),
        max_resident_encoded_bytes: int = (DEFAULT_MAX_RESIDENT_ENCODED_BYTES),
    ) -> None:
        self._library_lock = Lock()

        self._archive = HistoricalArchiveIndex(
            canonical_dir or default_canonical_dir(),
            max_resident_datasets=(max_resident_datasets),
            max_resident_encoded_bytes=(max_resident_encoded_bytes),
        )

        self.canonical_dir = self._archive.directory

        self._replays = SingleFlightCache[
            str,
            HistoricalTelemetryReplay,
        ](
            max_entries=4,
            max_in_flight=2,
        )

        self._frames = SingleFlightCache[
            tuple[str, int],
            dict[str, Any],
        ](
            max_entries=64,
            max_in_flight=4,
        )

        self._counterfactuals = SingleFlightCache[
            tuple[str, str, int],
            dict[str, Any],
        ](
            max_entries=32,
            max_in_flight=2,
        )

    def _invalidate_caches_locked(
        self,
        digests: set[str],
    ) -> None:
        """Discard research results for invalidated archive identities."""

        if not digests:
            return

        self._replays.discard_where(lambda digest: digest in digests)

        self._frames.discard_where(lambda key: key[0] in digests)

        self._counterfactuals.discard_where(lambda key: key[0] in digests)

    def _ensure_loaded(self) -> None:
        """Refresh metadata while holding the library lock."""

        invalidated = self._archive.refresh()

        self._invalidate_caches_locked(invalidated)

    def _require_dataset(
        self,
        digest: str,
    ) -> CanonicalRaceDataset:
        """Validate and hydrate only the requested dataset."""

        with self._library_lock:
            dataset, invalidated = self._archive.lookup(digest)

            if invalidated:
                self._invalidate_caches_locked({digest})

            if dataset is None:
                raise DashboardError("Unknown or unvalidated " "historical race digest.")

            return dataset

    def _replay_for(
        self,
        digest: str,
        dataset: CanonicalRaceDataset | None = None,
    ) -> HistoricalTelemetryReplay:
        """Reuse content-addressed replay evidence."""

        selected = dataset if dataset is not None else self._require_dataset(digest)

        replay = self._replays.get_or_compute(
            digest,
            lambda: build_canonical_replay(
                selected,
                DEFAULT_REPLAY_POLICY,
            ),
        )

        with self._library_lock:
            if not self._archive.is_valid(digest):
                self._replays.discard_where(lambda key: key == digest)

        return replay

    def catalog_payload(
        self,
    ) -> dict[str, Any]:
        """Return a refreshed metadata-only historical catalog."""

        with self._library_lock:
            return self._catalog_payload_locked()

    def _catalog_payload_locked(
        self,
    ) -> dict[str, Any]:
        self._ensure_loaded()

        return self._archive.catalog_payload()

    def archive_statistics(
        self,
    ) -> ArchiveStatistics:
        """Return archive indexing and residency statistics."""

        with self._library_lock:
            return self._archive.statistics()

    def session_payload(self, digest: str) -> dict[str, Any]:
        ds = self._require_dataset(digest)
        meta = ds.metadata
        scheduled_laps = meta.scheduled_laps or ds.maximum_lap_number or 1

        return {
            "schema_version": "1.0.0",
            "deployment_authorized": False,
            "source_mode": "historical_replay",
            "digest": digest,
            "metadata": {
                "session_key": ds.session.session_key,
                "season": ds.session.race.season,
                "round_number": ds.session.race.round_number,
                "session_type": ds.session.session_type.value,
                "event_name": meta.event_name,
                "session_name": meta.session_name,
                "circuit_name": meta.circuit_name,
                "circuit_id": meta.circuit_id,
                "country": meta.country,
                "scheduled_at": (
                    None if meta.scheduled_at is None else meta.scheduled_at.isoformat()
                ),
                "scheduled_laps": scheduled_laps,
                "source": meta.provenance.source,
                "provider_version": meta.provenance.provider_version,
                "snapshot_manifest_sha256": meta.provenance.snapshot_manifest_sha256,
                "car_telemetry_available": False,
                "circuit_geometry_available": False,
            },
            "drivers": [
                {
                    "driver_id": d.driver_id,
                    "driver_number": d.driver_number,
                    "abbreviation": d.abbreviation,
                    "first_name": d.first_name,
                    "last_name": d.last_name,
                    "constructor_id": d.constructor_id,
                    "constructor_name": d.constructor_name,
                }
                for d in ds.drivers
            ],
            "results": [
                {
                    "driver_id": r.driver_id,
                    "driver_number": r.driver_number,
                    "finishing_position": r.finishing_position,
                    "classified_position": r.classified_position,
                    "grid_position": r.grid_position,
                    "completed_laps": r.completed_laps,
                    "race_time_seconds": r.race_time_seconds,
                    "gap_to_winner_seconds": r.gap_to_winner_seconds,
                    "points": r.points,
                    "status": r.status,
                }
                for r in sorted(
                    ds.results,
                    key=lambda item: (
                        item.finishing_position if item.finishing_position is not None else 999,
                        item.driver_id,
                    ),
                )
            ],
            "laps": [
                {
                    "driver_id": lap.driver_id,
                    "lap_number": lap.lap_number,
                    "lap_start_seconds": lap.lap_start_seconds,
                    "lap_end_seconds": lap.lap_end_seconds,
                    "lap_time_seconds": lap.lap_time_seconds,
                    "sector_1_seconds": lap.sector_1_seconds,
                    "sector_2_seconds": lap.sector_2_seconds,
                    "sector_3_seconds": lap.sector_3_seconds,
                    "position": lap.position,
                    "stint_number": lap.stint_number,
                    "compound": lap.compound.value,
                    "tyre_age_laps": lap.tyre_age_laps,
                    "fresh_tyre": lap.fresh_tyre,
                    "pit_in_seconds": lap.pit_in_seconds,
                    "pit_out_seconds": lap.pit_out_seconds,
                    "track_status": lap.track_status,
                    "is_accurate": lap.is_accurate,
                    "is_deleted": lap.is_deleted,
                    "quality_flag": lap.quality_flag.value,
                }
                for lap in ds.laps
            ],
            "tyre_stints": [
                {
                    "driver_id": st.driver_id,
                    "stint_number": st.stint_number,
                    "compound": st.compound.value,
                    "first_lap": st.first_lap,
                    "last_lap": st.last_lap,
                    "stint_length": st.last_lap - st.first_lap + 1,
                    "initial_tyre_age_laps": st.initial_tyre_age_laps,
                    "final_tyre_age_laps": st.final_tyre_age_laps,
                    "fresh_tyre": st.fresh_tyre,
                }
                for st in ds.tyre_stints
            ],
            "pit_stops": [
                {
                    "driver_id": ps.driver_id,
                    "stop_number": ps.stop_number,
                    "pit_in_lap": ps.pit_in_lap,
                    "pit_out_lap": ps.pit_out_lap,
                    "pit_in_seconds": ps.pit_in_seconds,
                    "pit_out_seconds": ps.pit_out_seconds,
                    "pit_duration_seconds": (
                        None
                        if ps.pit_in_seconds is None or ps.pit_out_seconds is None
                        else round(ps.pit_out_seconds - ps.pit_in_seconds, 3)
                    ),
                    "incoming_compound": ps.incoming_compound.value,
                    "outgoing_compound": ps.outgoing_compound.value,
                }
                for ps in ds.pit_stops
            ],
            "weather": [
                {
                    "observation_seconds": w.observation_seconds,
                    "air_temperature_celsius": w.air_temperature_celsius,
                    "track_temperature_celsius": w.track_temperature_celsius,
                    "humidity_percent": w.humidity_percent,
                    "pressure_hpa": w.pressure_hpa,
                    "wind_speed_mps": w.wind_speed_mps,
                    "rainfall": w.rainfall,
                }
                for w in ds.weather
            ],
            "race_control": [
                {
                    "event_id": rc.event_id,
                    "event_seconds": rc.event_seconds,
                    "lap_number": rc.lap_number,
                    "category": rc.category.value,
                    "flag": rc.flag,
                    "scope": rc.scope,
                    "sector": rc.sector,
                    "message": rc.message,
                }
                for rc in ds.race_control_events
            ],
        }

    def replay_frame_payload(
        self,
        digest: str,
        lap: int,
    ) -> dict[str, Any]:
        """Return an isolated cached causal replay frame."""

        dataset = self._require_dataset(digest)

        max_lap = dataset.maximum_lap_number

        if type(lap) is not int or not 1 <= lap <= max_lap:
            raise DashboardError(f"Historical replay lap must be between " f"1 and {max_lap}.")

        key = (digest, lap)

        payload = self._frames.get_or_compute(
            key,
            lambda: self._compute_replay_frame(
                digest,
                lap,
            ),
        )

        with self._library_lock:
            if not self._archive.is_valid(digest):
                self._frames.discard_where(lambda candidate: candidate == key)

        return deepcopy(payload)

    def cache_statistics(
        self,
    ) -> dict[str, CacheStatistics]:
        """Provide process-local historical performance statistics."""

        return {
            "replays": self._replays.statistics(),
            "frames": self._frames.statistics(),
            "counterfactuals": (self._counterfactuals.statistics()),
        }

    def _compute_replay_frame(self, digest: str, lap: int) -> dict[str, Any]:
        """Causal availability-aware historical replay snapshot at end of `lap`."""
        ds = self._require_dataset(digest)
        max_lap = ds.maximum_lap_number
        if type(lap) is not int or not 1 <= lap <= max_lap:
            raise DashboardError(f"Historical replay lap must be between 1 and {max_lap}.")

        replay = self._replay_for(digest, ds)
        # Compute cutoff strictly from the leader's lap completion + hypothetical delay
        lap_end_times = [
            item.lap_end_seconds
            for item in ds.laps
            if item.lap_number == lap and item.lap_end_seconds is not None
        ]
        if not lap_end_times:
            raise DashboardError("No timestamped lap completions available at this lap.")

        cutoff_ms = min(
            replay.journal.last_available_time_ms or 0,
            milliseconds(min(lap_end_times)) + DEFAULT_REPLAY_POLICY.lap_delay_ms,
        )

        view = replay.journal.as_of(cutoff_ms)
        scheduled_laps = ds.metadata.scheduled_laps or max_lap
        config = ObservedRaceConfiguration(
            session=ds.session,
            scheduled_laps=scheduled_laps,
            driver_ids=tuple(d.driver_id for d in ds.drivers),
        )
        observed = reconstruct_observed_state(view, config)
        driver_meta = {d.driver_id: d for d in ds.drivers}

        rows = []
        for drv in observed.drivers:
            t = drv.timing.current_value
            ty = drv.tyre.current_value
            info = driver_meta[drv.driver_id]
            rows.append(
                {
                    "driver_id": drv.driver_id,
                    "abbreviation": info.abbreviation,
                    "driver_number": info.driver_number,
                    "constructor_name": info.constructor_name,
                    "timing_status": drv.timing.status.value,
                    "completed_laps": None if t is None else t.completed_laps,
                    "position": None if t is None else t.position,
                    "last_lap_time_seconds": None if t is None else t.last_lap_time_seconds,
                    "gap_to_leader_seconds": None if t is None else t.gap_to_leader_seconds,
                    "laps_down": None if t is None else t.laps_down,
                    "tyre_status": drv.tyre.status.value,
                    "compound": None if ty is None else ty.compound.value,
                    "tyre_age_laps": None if ty is None else ty.age_laps,
                    "stint_number": None if ty is None else ty.stint_number,
                    "fresh_tyre": None if ty is None else ty.fresh_tyre,
                    "retirement_status": drv.retirement.status.value,
                    "retired": drv.retirement.current_value,
                }
            )

        rows.sort(
            key=lambda r: (
                r["position"] if isinstance(r["position"], int) else 999,
                str(r["driver_id"]),
            )
        )

        control = observed.control_for("session")
        wx = observed.weather
        visible_rc = [
            {
                "event_id": rc.event_id,
                "event_seconds": rc.event_seconds,
                "lap_number": rc.lap_number,
                "category": rc.category.value,
                "flag": rc.flag,
                "message": rc.message,
            }
            for rc in ds.race_control_events
            if (
                rc.event_seconds is not None
                and milliseconds(rc.event_seconds) + DEFAULT_REPLAY_POLICY.control_delay_ms
                <= cutoff_ms
            )
        ][-12:]

        return {
            "schema_version": "1.0.0",
            "deployment_authorized": False,
            "source_mode": "historical_replay",
            "historical_availability_measured": False,
            "replay_policy": DEFAULT_REPLAY_POLICY.model_dump(mode="json"),
            "digest": digest,
            "lap": lap,
            "max_lap": max_lap,
            "cutoff_ms": cutoff_ms,
            "view_fingerprint": observed.view_fingerprint,
            "journal_fingerprint": replay.metadata.journal_fingerprint,
            "omission_count": len(replay.metadata.omissions),
            "drivers": rows,
            "conditions": {
                "condition": (
                    None
                    if control is None or control.condition.current_value is None
                    else control.condition.current_value.value
                ),
                "control_status": (
                    "missing" if control is None else control.condition.status.value
                ),
                "pit_lane_closed": (
                    None if control is None else control.pit_lane_closed.current_value
                ),
                "air_temperature_celsius": wx.air_temperature_celsius.current_value,
                "track_temperature_celsius": wx.track_temperature_celsius.current_value,
                "humidity_percent": wx.humidity_percent.current_value,
                "wind_speed_mps": wx.wind_speed_mps.current_value,
                "rainfall": wx.rainfall.current_value,
                "weather_status": wx.track_temperature_celsius.status.value,
            },
            "recent_race_control": visible_rc,
        }

    def counterfactual_payload(
        self,
        digest: str,
        driver_id: str,
        lap: int,
    ) -> dict[str, Any]:
        """Run bounded counterfactual strategy research from historical lap <= `lap`.

        Strictly excludes future laps and final results from simulation inputs;
        presents actual historical result separately for honest post-hoc comparison.
        """
        self._require_dataset(digest)
        return self._cached_counterfactual(digest, driver_id, lap)

    def _cached_counterfactual(
        self,
        digest: str,
        driver_id: str,
        lap: int,
    ) -> dict[str, Any]:
        """Share identical research computations without mutable aliases."""

        self._require_dataset(digest)

        # Boolean and integer values must never share a cache key.
        # Preserve existing evaluation behavior for invalid lap types.
        if type(lap) is not int:
            return self._compute_counterfactual(
                digest,
                driver_id,
                lap,
            )

        key = (
            digest,
            driver_id,
            lap,
        )

        payload = self._counterfactuals.get_or_compute(
            key,
            lambda: self._compute_counterfactual(
                digest,
                driver_id,
                lap,
            ),
        )

        with self._library_lock:
            if not self._archive.is_valid(digest):
                self._counterfactuals.discard_where(lambda candidate: candidate == key)

        return deepcopy(payload)

    def _compute_counterfactual(
        self,
        digest: str,
        driver_id: str,
        lap: int,
    ) -> dict[str, Any]:
        ds = self._require_dataset(digest)
        max_lap = ds.metadata.scheduled_laps or ds.maximum_lap_number
        if type(lap) is not int or not 2 <= lap <= max_lap - 2:
            return {
                "schema_version": "1.0.0",
                "deployment_authorized": False,
                "eligible": False,
                "reason": (
                    f"Counterfactual evaluation requires lap between 2 and {max_lap - 2} "
                    "so remaining-race strategy alternatives exist."
                ),
            }

        driver_ids_all = {d.driver_id for d in ds.drivers}
        if driver_id not in driver_ids_all:
            raise DashboardError("Unknown driver for this historical race.")

        # STRICTLY CAUSAL INPUTS: ONLY laps <= lap (never future laps or final results!)
        laps_up_to = [item for item in ds.laps if item.lap_number <= lap]
        target_laps = [item for item in laps_up_to if item.driver_id == driver_id]
        target_at_lap = next((item for item in target_laps if item.lap_number == lap), None)

        if target_at_lap is None or target_at_lap.lap_end_seconds is None:
            return {
                "schema_version": "1.0.0",
                "deployment_authorized": False,
                "eligible": False,
                "reason": (
                    f"Driver {driver_id} has no completed lap observation at Lap {lap} "
                    "(possible retirement or missing timing)."
                ),
            }

        # Select target driver + closest running rivals by position at `lap`
        at_lap_rows = [
            item
            for item in laps_up_to
            if item.lap_number == lap and item.lap_end_seconds is not None
        ]
        historical_input_cutoff_ms = max(
            milliseconds(row.lap_end_seconds)
            for row in at_lap_rows
            if row.lap_end_seconds is not None
        ) + max(
            DEFAULT_REPLAY_POLICY.lap_delay_ms,
            DEFAULT_REPLAY_POLICY.tyre_delay_ms,
        )

        laps_up_to = [
            item
            for item in laps_up_to
            if item.lap_end_seconds is not None
            and milliseconds(item.lap_end_seconds) + DEFAULT_REPLAY_POLICY.lap_delay_ms
            <= historical_input_cutoff_ms
        ]

        at_lap_rows.sort(
            key=lambda item: (
                item.position if item.position is not None else 999,
                item.lap_end_seconds or 0.0,
            )
        )
        target_idx = next(
            (idx for idx, row in enumerate(at_lap_rows) if row.driver_id == driver_id),
            0,
        )
        rivals_by_proximity = sorted(
            (row for row in at_lap_rows if row.driver_id != driver_id),
            key=lambda row: (
                abs(
                    next(
                        (i for i, r in enumerate(at_lap_rows) if r.driver_id == row.driver_id),
                        999,
                    )
                    - target_idx
                ),
                row.driver_id,
            ),
        )
        selected_ids: list[str] = [driver_id]
        for row in rivals_by_proximity:
            selected_ids.append(row.driver_id)
            if len(selected_ids) >= COUNTERFACTUAL_MAX_DRIVERS:
                break

        if len(selected_ids) < 2:
            return {
                "schema_version": "1.0.0",
                "deployment_authorized": False,
                "eligible": False,
                "reason": "Insufficient running cars with valid lap completion at this cutoff.",
            }

        # Re-order selected drivers by their observed order at `lap`
        order_map = {row.driver_id: idx for idx, row in enumerate(at_lap_rows)}
        selected_ids.sort(key=lambda did: order_map.get(did, 999))
        selected_tuple = tuple(selected_ids)

        circuit_id = ds.metadata.circuit_id or f"historical_{ds.session.session_key}"
        remaining_laps = min(4, max_lap - lap)
        sim_total_laps = lap + remaining_laps

        model_fp = telemetry_fingerprint(
            {
                "mode": "historical_counterfactual_linear_model",
                "digest": digest,
                "lap": lap,
                "horizon_laps": remaining_laps,
            }
        )

        inference = HierarchicalRaceInferenceAdapter(
            model_fingerprint=model_fp,
            predictor=lambda req: 0.14 * (req.tyre_age_laps - req.reference_age_laps),
        )
        vehicle_cfg = SimulationVehicleConfig(
            compound_profiles=(
                SimulationCompoundProfile(TyreDegradationCompound.SOFT, -0.45, 0.14),
                SimulationCompoundProfile(TyreDegradationCompound.MEDIUM, 0.0, 0.08),
                SimulationCompoundProfile(TyreDegradationCompound.HARD, 0.40, 0.045),
            )
        )
        pit_model = PitLossModel(
            PitLossCircuitProfile(
                circuit_id=circuit_id,
                profiles=tuple(
                    PitLossConditionProfile(
                        cond,
                        PitLossComponents(20.0, 2.5, 0.5, 10.0),
                        1.0,
                    )
                    for cond in (
                        PitTrackCondition.GREEN,
                        PitTrackCondition.YELLOW,
                        PitTrackCondition.SAFETY_CAR,
                        PitTrackCondition.VIRTUAL_SAFETY_CAR,
                    )
                ),
            )
        )
        engine = TimedRaceEngine(
            EventSimulationEngine(
                VehicleSimulationEngine(
                    WeatherCapableVehicleModel(inference.vehicle_model(circuit_id, vehicle_cfg)),
                    pit_model,
                )
            )
        )

        # Build causal state at `lap` using ONLY historical laps <= `lap`
        def _sim_compound(comp: TyreCompound) -> TyreDegradationCompound:
            mapping = {
                TyreCompound.SOFT: TyreDegradationCompound.SOFT,
                TyreCompound.MEDIUM: TyreDegradationCompound.MEDIUM,
                TyreCompound.HARD: TyreDegradationCompound.HARD,
                TyreCompound.INTERMEDIATE: TyreDegradationCompound.INTERMEDIATE,
                TyreCompound.WET: TyreDegradationCompound.WET,
            }
            return mapping.get(comp, TyreDegradationCompound.MEDIUM)

        sim_drivers: list[SimulationDriverState] = []
        sim_entries: list[SimulationVehicleEntry] = []
        base_elapsed = min(
            row.lap_end_seconds
            for row in at_lap_rows
            if row.driver_id in selected_tuple and row.lap_end_seconds is not None
        )
        baseline_clock = max(100.0, float(lap) * 90.0)

        for grid_pos, did in enumerate(selected_tuple, 1):
            drv_laps = [
                item
                for item in laps_up_to
                if item.driver_id == did and item.lap_time_seconds is not None
            ]
            accurate = [
                item.lap_time_seconds
                for item in drv_laps
                if item.is_accurate is not False and item.lap_time_seconds is not None
            ]
            ref_pace = float(median(accurate)) if accurate else 95.0
            ref_pace = max(55.0, min(160.0, ref_pace))

            row_at_lap = next(item for item in at_lap_rows if item.driver_id == did)
            comp = _sim_compound(row_at_lap.compound)
            age = row_at_lap.tyre_age_laps if row_at_lap.tyre_age_laps is not None else lap
            age = max(0, min(40, age))
            elapsed = baseline_clock + max(
                0.0,
                (row_at_lap.lap_end_seconds or base_elapsed) - base_elapsed,
            )

            sim_drivers.append(
                SimulationDriverState(
                    driver_id=did,
                    grid_position=grid_pos,
                    completed_laps=lap,
                    elapsed_time_seconds=elapsed,
                )
            )
            sim_entries.append(
                SimulationVehicleEntry(
                    vehicle=SimulationVehicleState(
                        driver_id=did,
                        tyre=StrategyTyreSet(f"{did}_CUR", comp, age, False),
                        fuel_kg=max(10.0, (sim_total_laps - lap) * 1.8 + 4.0),
                        reference_lap_time_seconds=ref_pace,
                    ),
                    inventory=StrategyTyreInventory(
                        (
                            StrategyTyreSet(f"{did}_SOFT_NEW", TyreDegradationCompound.SOFT, 0),
                            StrategyTyreSet(f"{did}_MED_NEW", TyreDegradationCompound.MEDIUM, 0),
                            StrategyTyreSet(f"{did}_HARD_NEW", TyreDegradationCompound.HARD, 0),
                            SimulationTyreSet(
                                f"{did}_INTER_NEW", TyreDegradationCompound.INTERMEDIATE, 0
                            ),
                        )
                    ),
                )
            )

        vehicle_state = VehicleSimulationState(
            RaceSimulationState(
                RaceSimulationConfig(circuit_id, sim_total_laps, allow_lapped_finishes=True),
                tuple(sim_drivers),
            ),
            tuple(sim_entries),
        )

        # Build zero-step checkpoint directly from causal historical state
        schedule = TimedRaceSchedule(
            SimulationEventSchedule(
                sim_total_laps,
                tuple(
                    SimulationRaceEvent(l_num, weather=SimulationWeather.DRY)
                    for l_num in range(1, sim_total_laps + 1)
                ),
            )
        )
        checkpoint = MidRaceCheckpoint.from_history(
            engine.run(vehicle_state, schedule, maximum_steps=0)
        )

        cutoff_ms = round(checkpoint.state.wall_clock_seconds * 1000)
        envelopes: list[TelemetryEnvelope] = [
            TelemetryEnvelope(
                session=ds.session,
                source="historical_counterfactual_cutoff",
                record_id=f"{cutoff_ms}_weather",
                source_mode=TelemetrySourceMode.HISTORICAL_REPLAY,
                event_time_ms=cutoff_ms,
                available_time_ms=cutoff_ms,
                observation=TelemetryWeather(surface=TelemetrySurface.DRY, rainfall=False),
            ),
            TelemetryEnvelope(
                session=ds.session,
                source="historical_counterfactual_cutoff",
                record_id=f"{cutoff_ms}_control",
                source_mode=TelemetrySourceMode.HISTORICAL_REPLAY,
                event_time_ms=cutoff_ms,
                available_time_ms=cutoff_ms,
                observation=TelemetryRaceControl(
                    condition=TelemetryTrackCondition.GREEN,
                    pit_lane_closed=False,
                ),
            ),
        ]
        for idx, did in enumerate(selected_tuple, 1):
            row_at_lap = next(item for item in at_lap_rows if item.driver_id == did)
            envelopes.extend(
                (
                    TelemetryEnvelope(
                        session=ds.session,
                        source="historical_counterfactual_cutoff",
                        record_id=f"{cutoff_ms}_{did}_timing",
                        source_mode=TelemetrySourceMode.HISTORICAL_REPLAY,
                        event_time_ms=cutoff_ms,
                        available_time_ms=cutoff_ms,
                        observation=TelemetryTiming(
                            driver_id=did,
                            completed_laps=lap,
                            position=idx,
                            last_lap_time_seconds=row_at_lap.lap_time_seconds,
                            laps_down=0,
                            retired=False,
                        ),
                    ),
                    TelemetryEnvelope(
                        session=ds.session,
                        source="historical_counterfactual_cutoff",
                        record_id=f"{cutoff_ms}_{did}_tyre",
                        source_mode=TelemetrySourceMode.HISTORICAL_REPLAY,
                        event_time_ms=cutoff_ms,
                        available_time_ms=cutoff_ms,
                        observation=TelemetryTyreObservation(
                            driver_id=did,
                            compound=row_at_lap.compound,
                            age_laps=row_at_lap.tyre_age_laps or lap,
                            tyre_set_id=f"{did}_CUR",
                        ),
                    ),
                )
            )

        journal = TelemetryJournal(session=ds.session).ingest(tuple(envelopes))
        view = journal.as_of(cutoff_ms)
        obs_cfg = ObservedRaceConfiguration(
            session=ds.session,
            scheduled_laps=sim_total_laps,
            driver_ids=selected_tuple,
        )
        features = build_live_features(view, obs_cfg, circuit_id)
        context = LiveCheckpointContext(
            ds.session,
            checkpoint,
            "historical_counterfactual_explicit_assumptions",
        )

        scenarios = MidRaceScenarioConfig(
            event_configuration=SimulationEventConfig(
                minor_incident_probability=0.0,
                major_incident_probability=0.0,
                mechanical_retirement_probability=0.0,
                safety_car_probability=0.08,
                virtual_safety_car_probability=0.05,
                rain_start_probability=0.0,
                rain_end_probability=0.0,
            ),
            red_flag_probability=0.0,
        )
        runner = MidRaceMonteCarloSimulator(
            engine,
            model_fp,
            MonteCarloConfig(trials=2, seed=41),
            scenarios,
        )
        policy = LiveStrategyPolicy(lookahead_laps=2)
        decision = evaluate_live_strategy(
            view,
            features,
            context,
            runner,
            driver_id,
            policy=policy,
        )
        explanation = explain_live_strategy(view, decision, runner)
        sensitivity = evaluate_strategy_sensitivity(
            view,
            decision,
            runner,
            scenario_cases=(
                ScenarioStressCase(
                    "elevated_safety_car",
                    replace(
                        scenarios,
                        event_configuration=replace(
                            scenarios.event_configuration,
                            safety_car_probability=0.45,
                        ),
                    ),
                ),
            ),
            policy_cases=(
                RiskPolicyCase(
                    "strict_gain_threshold",
                    replace(policy, minimum_expected_position_gain=0.5),
                ),
            ),
        )
        report = build_strategy_report(
            view,
            decision,
            runner,
            explanation,
            sensitivity=sensitivity,
        )

        # ACTUAL HISTORICAL RESULT (Strictly post-hoc display only — never fed to simulation!)
        actual_result = next((r for r in ds.results if r.driver_id == driver_id), None)
        actual_stints = [st for st in ds.tyre_stints if st.driver_id == driver_id]
        actual_stops = [ps for ps in ds.pit_stops if ps.driver_id == driver_id]

        return {
            "schema_version": "1.0.0",
            "deployment_authorized": False,
            "historically_calibrated": False,
            "eligible": True,
            "digest": digest,
            "driver_id": driver_id,
            "cutoff_lap": lap,
            "historical_input_cutoff_ms": historical_input_cutoff_ms,
            "simulated_horizon_laps": remaining_laps,
            "simulated_field_drivers": list(selected_tuple),
            "explicit_assumptions": [
                (
                    "Lap-aligned field snapshot: the historical input cutoff follows the latest "
                    "timestamped completion of the chosen lap plus hypothetical availability "
                    "delays, not the instant the selected driver crosses the line."
                ),
                (
                    "Dry surface, green track, and open pit lane are modeled starting "
                    "assumptions, not observed historical conditions."
                ),
                (
                    "Two Monte Carlo trials provide a bounded research illustration, "
                    "not calibrated outcome probabilities."
                ),
                (
                    f"Evaluated over bounded {remaining_laps}-lap counterfactual horizon "
                    f"from Lap {lap} using {len(selected_tuple)} nearest running cars."
                ),
                (
                    "Fuel mass and unmeasured physical tyre inventory sets are explicitly "
                    "assumed (not recorded in historical telemetry)."
                ),
                (
                    "Reference pace derived strictly from causal median accurate lap times "
                    f"at or before Lap {lap}; future laps and final classification were "
                    "excluded from simulation inputs."
                ),
                (
                    "Actual historical result and simulated baseline are distinct; "
                    "simulated outcomes are conditional on research physics assumptions."
                ),
            ],
            "actual_historical_result": {
                "finishing_position": (
                    None if actual_result is None else actual_result.finishing_position
                ),
                "classified_position": (
                    None if actual_result is None else actual_result.classified_position
                ),
                "grid_position": None if actual_result is None else actual_result.grid_position,
                "completed_laps": None if actual_result is None else actual_result.completed_laps,
                "race_time_seconds": (
                    None if actual_result is None else actual_result.race_time_seconds
                ),
                "gap_to_winner_seconds": (
                    None if actual_result is None else actual_result.gap_to_winner_seconds
                ),
                "status": None if actual_result is None else actual_result.status,
                "actual_stints": [
                    {
                        "stint_number": st.stint_number,
                        "compound": st.compound.value,
                        "first_lap": st.first_lap,
                        "last_lap": st.last_lap,
                    }
                    for st in actual_stints
                ],
                "actual_pit_stops": [
                    {
                        "stop_number": ps.stop_number,
                        "pit_in_lap": ps.pit_in_lap,
                        "incoming_compound": ps.incoming_compound.value,
                        "outgoing_compound": ps.outgoing_compound.value,
                    }
                    for ps in actual_stops
                ],
            },
            "report": report.model_dump(mode="json"),
        }


def encode_historical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
