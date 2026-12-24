"""Export verified synthetic evidence for the hosted research application."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from f1_rsai.dashboard.dashboard_contract import DashboardCatalog, DashboardFrame
from f1_rsai.dashboard.dashboard_data import (
    build_dashboard_catalog,
    build_dashboard_dataset,
    build_dashboard_frame,
    encode_dashboard_payload,
    verify_dashboard_frame,
)
from f1_rsai.dashboard.dashboard_demo import build_studio_demo_history
from f1_rsai.data.telemetry_contract import TelemetrySourceMode

RELEASE_VERSION = "1.0.0"
MAX_RESPONSE_BYTES = 4_000_000
MAX_SNAPSHOT_BYTES = 24 * 1024 * 1024


def checked_payload(
    payload: DashboardCatalog | DashboardFrame,
) -> dict[str, Any]:
    encoded = encode_dashboard_payload(payload)
    if len(encoded) > MAX_RESPONSE_BYTES:
        raise ValueError("Hosted response exceeds the configured size budget.")

    result = json.loads(encoded)

    if not isinstance(result, dict):
        raise TypeError("Expected a dashboard JSON object.")

    if result.get("deployment_authorized") is not False:
        raise ValueError("Operationally authorized evidence cannot be published.")

    return result


def canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def export_release(output: Path) -> None:
    view, histories = build_studio_demo_history()

    if not view.records:
        raise ValueError("Synthetic telemetry journal is empty.")

    if any(
        record.source_mode != TelemetrySourceMode.SYNTHETIC
        for record in view.records
    ):
        raise ValueError("Only synthetic telemetry may be published.")

    dataset = build_dashboard_dataset(
        view,
        histories,
        expected_history_fingerprints={
            history.driver_id: history.fingerprint()
            for history in histories
        },
        expected_view_fingerprint=view.fingerprint(),
    )

    if not dataset.circuit_id.startswith("synthetic"):
        raise ValueError("Only synthetic research datasets may be published.")

    catalog = build_dashboard_catalog(dataset)
    catalog_payload = checked_payload(catalog)

    if catalog.latest_view_cutoff_ms > 2**53 - 1:
        raise ValueError("Catalog cutoff exceeds the browser integer range.")

    frames: dict[str, list[dict[str, Any]]] = {}

    for driver in catalog.drivers:
        driver_frames: list[dict[str, Any]] = []

        for index, decision in enumerate(driver.decisions):
            cutoff = decision.cutoff_ms

            frame = build_dashboard_frame(
                dataset,
                driver.driver_id,
                cutoff_ms=cutoff,
            )

            verify_dashboard_frame(dataset, frame)
            payload = checked_payload(frame)

            if index + 1 < len(driver.decisions):
                boundary = driver.decisions[index + 1].cutoff_ms - 1
            else:
                boundary = catalog.latest_view_cutoff_ms

            boundary_frame = build_dashboard_frame(
                dataset,
                driver.driver_id,
                cutoff_ms=boundary,
            )

            verify_dashboard_frame(dataset, boundary_frame)

            projected = dict(payload)
            projected["requested_cutoff_ms"] = boundary
            projected["decision_age_ms"] = boundary - cutoff

            if projected != checked_payload(boundary_frame):
                raise ValueError(
                    "Hosted decision selection differs from the research engine."
                )

            base = dict(payload)
            base.pop("requested_cutoff_ms")
            base.pop("decision_age_ms")

            driver_frames.append(
                {
                    "cutoff_ms": cutoff,
                    "payload": canonical_json(base),
                }
            )

        if not driver_frames:
            raise ValueError("A published driver has no verified decisions.")

        frames[driver.driver_id] = driver_frames

    snapshot = {
        "schema_version": "1.0.0",
        "release_version": RELEASE_VERSION,
        "publication_mode": "precomputed_synthetic_research",
        "source_mode": "synthetic",
        "deployment_authorized": False,
        "catalog": catalog_payload,
        "frames": frames,
    }

    raw = canonical_json(snapshot)
    encoded = raw.encode("utf-8")

    if len(encoded) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Hosted evidence exceeds the snapshot size budget.")

    digest = hashlib.sha256(encoded).hexdigest()

    module = (
        "// Generated from verified synthetic research evidence.\n"
        f"export const snapshotSha256 = {json.dumps(digest)};\n"
        f"export const snapshotText = {json.dumps(raw)};\n"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    temporary = output.with_suffix(".tmp")
    temporary.write_text(module, encoding="utf-8")
    temporary.replace(output)

    print(
        json.dumps(
            {
                "event": "release_snapshot_generated",
                "release_version": RELEASE_VERSION,
                "drivers": len(catalog.drivers),
                "frames": sum(len(rows) for rows in frames.values()),
                "snapshot_bytes": len(encoded),
                "snapshot_sha256": digest,
                "dataset_fingerprint": catalog.dataset_fingerprint,
                "deployment_authorized": False,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export verified synthetic F1-RSAI research evidence."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    export_release(args.output)


if __name__ == "__main__":
    main()
