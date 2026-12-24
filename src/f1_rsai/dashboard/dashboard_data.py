"""Trusted-history ingestion, causal replay selection and JSON presentation."""

from __future__ import annotations

import json
from collections.abc import Mapping

from f1_rsai.dashboard.dashboard_contract import (
    MAXIMUM_DASHBOARD_DRIVERS,
    MAXIMUM_DASHBOARD_JSON_BYTES,
    DashboardCatalog,
    DashboardDataset,
    DashboardDecisionPoint,
    DashboardDriverIndex,
    DashboardError,
    DashboardFrame,
    DashboardHistory,
    project_observations,
)
from f1_rsai.data.telemetry_stream import TelemetryView
from f1_rsai.modeling.race_strategy_history import (
    StrategyDecisionHistory,
    encode_strategy_history,
)


def build_dashboard_dataset(
    view: TelemetryView,
    histories: tuple[StrategyDecisionHistory, ...],
    *,
    expected_history_fingerprints: Mapping[str, str],
    expected_view_fingerprint: str | None = None,
) -> DashboardDataset:
    """Check external history anchors and historical telemetry prefixes.

    The caller must supply independently trusted history fingerprints.

    This operation is not a rerun of the original simulations
    or a form of cryptographic authentication.
    """

    view = TelemetryView.model_validate(view)

    if not 1 <= len(histories) <= MAXIMUM_DASHBOARD_DRIVERS:
        raise DashboardError("Dashboard driver budget exceeded.")

    identities = {history.driver_id for history in histories}

    if len(identities) != len(histories) or identities != set(expected_history_fingerprints):
        raise DashboardError("Dashboard history anchors must match every unique driver.")

    view_fingerprint = view.fingerprint()

    if expected_view_fingerprint is not None and view_fingerprint != expected_view_fingerprint:
        raise DashboardError("Dashboard telemetry view fingerprint mismatch.")

    entries = []
    size = 0

    for history in sorted(
        histories,
        key=lambda item: item.driver_id,
    ):
        if not history.records:
            raise DashboardError("An empty decision history cannot be displayed.")

        expected = expected_history_fingerprints[history.driver_id]

        try:
            history.verify_against_view(
                view,
                expected_fingerprint=expected,
            )

            size += len(encode_strategy_history(history))

        except ValueError as exc:
            raise DashboardError("Dashboard history failed integrity verification.") from exc

        if size > MAXIMUM_DASHBOARD_JSON_BYTES:
            raise DashboardError("Combined dashboard history budget exceeded.")

        entries.append(
            DashboardHistory(
                history=history,
                trusted_history_fingerprint=expected,
            )
        )

    return DashboardDataset(
        session=view.session,
        circuit_id=histories[0].circuit_id,
        latest_view_cutoff_ms=view.cutoff_ms,
        latest_view_fingerprint=view_fingerprint,
        histories=tuple(entries),
    )


def verify_dashboard_dataset(
    view: TelemetryView,
    dataset: DashboardDataset,
    *,
    expected_history_fingerprints: Mapping[str, str],
    expected_view_fingerprint: str | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    expected = build_dashboard_dataset(
        view,
        tuple(item.history for item in dataset.histories),
        expected_history_fingerprints=expected_history_fingerprints,
        expected_view_fingerprint=expected_view_fingerprint,
    )

    if dataset != expected:
        raise DashboardError("Dashboard dataset cannot be reproduced.")

    if expected_fingerprint is not None and dataset.fingerprint() != expected_fingerprint:
        raise DashboardError("Dashboard dataset fingerprint mismatch.")


def build_dashboard_catalog(
    dataset: DashboardDataset,
) -> DashboardCatalog:
    drivers = []

    for item in dataset.histories:
        points = []

        for record in item.history.records:
            report = record.report
            explanation = report.explanation
            summary = report.sensitivity

            points.append(
                DashboardDecisionPoint(
                    sequence=record.sequence,
                    cutoff_ms=(explanation.features.observed.cutoff_ms),
                    report_fingerprint=record.report_fingerprint,
                    reference_recommendation_id=(explanation.recommended_alternative_id),
                    robust_recommendation_id=(
                        None if summary is None else summary.robust_recommendation_id
                    ),
                )
            )

        drivers.append(
            DashboardDriverIndex(
                driver_id=item.history.driver_id,
                history_fingerprint=(item.trusted_history_fingerprint),
                decisions=tuple(points),
            )
        )

    return DashboardCatalog(
        session=dataset.session,
        circuit_id=dataset.circuit_id,
        dataset_fingerprint=dataset.fingerprint(),
        latest_view_cutoff_ms=dataset.latest_view_cutoff_ms,
        latest_view_fingerprint=dataset.latest_view_fingerprint,
        drivers=tuple(drivers),
    )


def build_dashboard_frame(
    dataset: DashboardDataset,
    driver_id: str,
    *,
    cutoff_ms: int | None = None,
) -> DashboardFrame:
    """Select the newest available decision at the requested cutoff.

    Future decisions are never substituted into an earlier
    replay frame.
    """

    requested = dataset.latest_view_cutoff_ms if cutoff_ms is None else cutoff_ms

    if type(requested) is not int or not 0 <= requested <= dataset.latest_view_cutoff_ms:
        raise DashboardError("Dashboard cutoff is outside the available telemetry interval.")

    entry = dataset.history_for(driver_id)

    record = next(
        (
            item
            for item in reversed(entry.history.records)
            if item.report.explanation.features.observed.cutoff_ms <= requested
        ),
        None,
    )

    if record is None:
        raise DashboardError("No verified decision is available at this cutoff.")

    observed = record.report.explanation.features.observed

    # All displayed telemetry is taken from the decision itself,
    # rather than from the later available telemetry view.

    return DashboardFrame(
        dataset_fingerprint=dataset.fingerprint(),
        session=dataset.session,
        circuit_id=dataset.circuit_id,
        driver_id=driver_id,
        requested_cutoff_ms=requested,
        latest_view_cutoff_ms=dataset.latest_view_cutoff_ms,
        decision_cutoff_ms=observed.cutoff_ms,
        decision_age_ms=(requested - observed.cutoff_ms),
        history_fingerprint=(entry.trusted_history_fingerprint),
        record_fingerprint=record.fingerprint(),
        history_record_count=len(entry.history.records),
        record=record,
        observations=project_observations(observed),
    )


def verify_dashboard_frame(
    dataset: DashboardDataset,
    frame: DashboardFrame,
) -> None:
    expected = build_dashboard_frame(
        dataset,
        frame.driver_id,
        cutoff_ms=frame.requested_cutoff_ms,
    )

    if expected != frame:
        raise DashboardError("Dashboard frame cannot be reproduced.")


def encode_dashboard_payload(
    payload: DashboardCatalog | DashboardFrame,
) -> bytes:
    """Produce canonical browser-facing JSON.

    Full telemetry journals and simulation trajectories are
    not exported by this operation.
    """

    if not isinstance(
        payload,
        (DashboardCatalog, DashboardFrame),
    ):
        raise DashboardError("Unsupported dashboard payload.")

    validated = type(payload).model_validate(payload)

    encoded = json.dumps(
        validated.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    if len(encoded) > MAXIMUM_DASHBOARD_JSON_BYTES:
        raise DashboardError("Dashboard payload budget exceeded.")

    return encoded
