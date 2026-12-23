"""Bounded, hash-linked research decision history with causal prefix checks."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import model_validator

from f1_rsai.data.canonical_race import (
    NonEmptyString,
    PositiveInteger,
    SessionIdentity,
)
from f1_rsai.data.telemetry_contract import (
    ArtifactDigest,
    TelemetryModel,
    telemetry_fingerprint,
)
from f1_rsai.data.telemetry_stream import (
    TelemetryView,
    reject_json_constant,
    unique_json_object,
)
from f1_rsai.modeling.race_hierarchical_inference_adapter import (
    HierarchicalRaceInferenceAdapter,
)
from f1_rsai.modeling.race_live_strategy import LiveStrategyDecision
from f1_rsai.modeling.race_mid_race_monte_carlo import (
    MidRaceMonteCarloSimulator,
)
from f1_rsai.modeling.race_simulation_contract import RaceSimulationError
from f1_rsai.modeling.race_strategy_reporting import (
    StrategyReport,
    verify_strategy_report,
)
from f1_rsai.modeling.race_strategy_sensitivity import (
    StrategySensitivityReport,
)

MAXIMUM_HISTORY_RECORDS = 256
MAXIMUM_HISTORY_BYTES = 64 * 1024 * 1024


class StrategyHistoryRecord(TelemetryModel):
    sequence: PositiveInteger
    previous_record_fingerprint: ArtifactDigest | None
    report: StrategyReport
    report_fingerprint: ArtifactDigest
    markdown_sha256: ArtifactDigest

    @model_validator(mode="after")
    def validate_record(self) -> StrategyHistoryRecord:
        if (
            self.report_fingerprint != self.report.fingerprint()
            or self.markdown_sha256 != self.report.markdown_fingerprint()
        ):
            raise RaceSimulationError("History report fingerprint mismatch.")

        return self

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))


class StrategyDecisionHistory(TelemetryModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    session: SessionIdentity
    circuit_id: NonEmptyString
    driver_id: NonEmptyString
    maximum_records: PositiveInteger = MAXIMUM_HISTORY_RECORDS
    records: tuple[StrategyHistoryRecord, ...] = ()
    deployment_authorized: Literal[False] = False

    @model_validator(mode="after")
    def validate_history(self) -> StrategyDecisionHistory:
        if not (len(self.records) <= self.maximum_records <= MAXIMUM_HISTORY_RECORDS):
            raise RaceSimulationError("Decision history record budget exceeded.")

        previous = None
        cutoff = -1

        for sequence, record in enumerate(
            self.records,
            start=1,
        ):
            explanation = record.report.explanation
            observed = explanation.features.observed

            if (
                record.sequence != sequence
                or record.previous_record_fingerprint != previous
                or observed.configuration.session != self.session
                or explanation.features.circuit_id != self.circuit_id
                or explanation.driver_id != self.driver_id
                or observed.cutoff_ms <= cutoff
            ):
                raise RaceSimulationError("Decision history chain, scope or cutoff mismatch.")

            previous = record.fingerprint()
            cutoff = observed.cutoff_ms

        return self

    @property
    def head_fingerprint(self) -> str | None:
        return self.records[-1].fingerprint() if self.records else None

    def fingerprint(self) -> str:
        return telemetry_fingerprint(self.model_dump(mode="json"))

    def verify_against_view(
        self,
        view: TelemetryView,
        *,
        expected_fingerprint: str | None = None,
    ) -> None:
        """Check the chain and every historical telemetry prefix.

        This checks structural integrity and historical evidence.
        It does not rerun the complete historical simulations.
        """

        StrategyDecisionHistory.model_validate(self)
        TelemetryView.model_validate(view)

        if view.session != self.session:
            raise RaceSimulationError("Decision history telemetry session mismatch.")

        if expected_fingerprint is not None and self.fingerprint() != expected_fingerprint:
            raise RaceSimulationError("Decision history fingerprint mismatch.")

        for record in self.records:
            observed = record.report.explanation.features.observed

            if observed.cutoff_ms > view.cutoff_ms:
                raise RaceSimulationError("Telemetry view predates decision history.")

            prefix = TelemetryView(
                session=view.session,
                cutoff_ms=observed.cutoff_ms,
                records=tuple(
                    packet
                    for packet in view.records
                    if packet.available_time_ms <= observed.cutoff_ms
                ),
            )

            if prefix.fingerprint() != observed.view_fingerprint:
                raise RaceSimulationError("Historical telemetry prefix changed.")

    def append_verified(
        self,
        view: TelemetryView,
        decision: LiveStrategyDecision,
        simulator: MidRaceMonteCarloSimulator,
        report: StrategyReport,
        *,
        sensitivity: StrategySensitivityReport | None = None,
        inference: HierarchicalRaceInferenceAdapter | None = None,
    ) -> StrategyDecisionHistory:
        """Return a new history.

        Identical same-cutoff submissions are idempotent.
        Existing historical decisions cannot be overwritten.
        """

        self.verify_against_view(view)

        verify_strategy_report(
            view,
            decision,
            simulator,
            report,
            sensitivity=sensitivity,
            inference=inference,
        )

        if (
            report.explanation.driver_id != self.driver_id
            or report.explanation.features.circuit_id != self.circuit_id
            or report.explanation.features.observed.configuration.session != self.session
        ):
            raise RaceSimulationError("Decision history report scope mismatch.")

        if self.records:
            last = self.records[-1]

            cutoff = last.report.explanation.features.observed.cutoff_ms

            if view.cutoff_ms == cutoff:
                if report == last.report:
                    return self

                raise RaceSimulationError("Conflicting decision at an existing cutoff.")

        record = StrategyHistoryRecord(
            sequence=len(self.records) + 1,
            previous_record_fingerprint=self.head_fingerprint,
            report=report,
            report_fingerprint=report.fingerprint(),
            markdown_sha256=report.markdown_fingerprint(),
        )

        return StrategyDecisionHistory(
            session=self.session,
            circuit_id=self.circuit_id,
            driver_id=self.driver_id,
            maximum_records=self.maximum_records,
            records=(
                *self.records,
                record,
            ),
        )


def encode_strategy_history(
    history: StrategyDecisionHistory,
) -> bytes:
    """Canonical UTF-8 export.

    The caller owns durable storage and trusted digest retention.
    """

    validated = StrategyDecisionHistory.model_validate(history)

    payload = json.dumps(
        validated.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    if len(payload) > MAXIMUM_HISTORY_BYTES:
        raise RaceSimulationError("Decision history byte budget exceeded.")

    return payload


def decode_strategy_history(
    payload: bytes,
    *,
    expected_fingerprint: str | None = None,
) -> StrategyDecisionHistory:
    if not isinstance(payload, bytes) or len(payload) > MAXIMUM_HISTORY_BYTES:
        raise RaceSimulationError("Invalid decision history payload size or type.")

    try:
        json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=unique_json_object,
            parse_constant=reject_json_constant,
        )

        history = StrategyDecisionHistory.model_validate_json(payload)

    except (
        ValueError,
        RecursionError,
    ) as exc:
        raise RaceSimulationError("Invalid decision history JSON.") from exc

    if encode_strategy_history(history) != payload:
        raise RaceSimulationError("Noncanonical decision history JSON.")

    if expected_fingerprint is not None and history.fingerprint() != expected_fingerprint:
        raise RaceSimulationError("Decision history fingerprint mismatch.")

    return history
