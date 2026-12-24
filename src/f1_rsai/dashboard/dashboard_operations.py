"""Offline reproducibility manifests and operational acceptance checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Sequence
from html.parser import HTMLParser
from http.client import HTTPConnection
from importlib.metadata import (
    PackageNotFoundError,
    version,
)
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.parse import urlencode, urlsplit

from f1_rsai.dashboard.dashboard_historical import (
    HistoricalRaceLibrary,
)
from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
)

DEPENDENCIES = (
    "numpy",
    "pandas",
    "scipy",
    "pydantic",
    "fastf1",
    "scikit-learn",
    "pyarrow",
    "joblib",
    "filelock",
    "requests",
    "requests-cache",
    "ruff",
    "black",
    "mypy",
    "pytest",
)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def canonical_json(
    value: Any,
) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def fingerprint(
    value: Any,
) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_fingerprint(
    path: Path,
) -> str:
    """Hash a regular local file without loading it into memory."""

    ensure_safe_ancestry(path)

    ensure_regular_file(path)

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {}

    for name in DEPENDENCIES:
        try:
            versions[name] = version(name)

        except PackageNotFoundError:
            versions[name] = "not-installed"

    return versions


def tree_manifest(
    root: Path,
    files: Sequence[Path],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_fingerprint(path),
        }
        for path in sorted(set(files))
    ]

    return {
        "file_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "fingerprint": fingerprint(rows),
    }


def collect_tree(
    directory: Path,
    *,
    python_only: bool = False,
) -> list[Path]:
    if not directory.is_dir():
        return []

    return [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and (not python_only or path.suffix == ".py")
    ]


def build_reproducibility_manifest(
    root: Path,
    historical_dir: Path | None = None,
) -> dict[str, Any]:
    """Describe local source, build and validated historical evidence.

    No credentials, environment variables or absolute race-data
    paths are included.
    """

    root = root.resolve()

    canonical_dir = (
        historical_dir
        if historical_dir is not None
        else root / "data" / "processed" / "fastf1" / "canonical"
    )

    library = HistoricalRaceLibrary(canonical_dir)

    catalog = library.catalog_payload()

    python_files = collect_tree(
        root / "src" / "f1_rsai",
        python_only=True,
    )

    python_files.extend(
        collect_tree(
            root / "tests",
            python_only=True,
        )
    )

    python_files.extend(
        collect_tree(
            root / "scripts",
            python_only=True,
        )
    )

    frontend_files = collect_tree(root / "frontend" / "src")

    frontend_files.extend(collect_tree(root / "frontend" / "tests"))

    configuration_files = [
        root / name
        for name in (
            "pyproject.toml",
            "config/dashboard.example.toml",
            "frontend/package.json",
            "frontend/package-lock.json",
            "frontend/index.html",
            "frontend/vite.config.ts",
            "frontend/vitest.config.ts",
            "frontend/tsconfig.json",
            "frontend/tsconfig.app.json",
            "frontend/tsconfig.node.json",
            "frontend/eslint.config.js",
            "launch_dashboard.cmd",
            "build_dashboard.cmd",
        )
        if (root / name).is_file()
    ]

    compiled_assets = collect_tree(root / "frontend" / "dist")

    sessions = [
        {
            "digest": row["digest"],
            "session_key": row["session_key"],
            "season": row["season"],
            "round_number": row["round_number"],
            "event_name": row["event_name"],
            "source": row["source"],
            "provider_version": (row["provider_version"]),
            "snapshot_manifest_sha256": (row["snapshot_manifest_sha256"]),
            "counts": row["counts"],
        }
        for row in catalog["sessions"]
    ]

    body: dict[str, Any] = {
        "schema_version": "1.0.0",
        "deployment_authorized": False,
        "read_only": True,
        "authentication_attempted": False,
        "network_contacted": False,
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "dependencies": installed_versions(),
        "python_source": tree_manifest(
            root,
            python_files,
        ),
        "frontend_source": tree_manifest(
            root,
            frontend_files,
        ),
        "configuration": tree_manifest(
            root,
            configuration_files,
        ),
        "compiled_frontend": tree_manifest(
            root,
            compiled_assets,
        ),
        "historical_archive": {
            "canonical_schema_version": (catalog["canonical_schema_version"]),
            "race_count": len(sessions),
            "races": sessions,
            "rejected_artifact_count": len(catalog["rejected_artifacts"]),
        },
    }

    return {
        **body,
        "reproducibility_fingerprint": (fingerprint(body)),
    }


class _ScriptSources(HTMLParser):
    """Extract compiled JavaScript references from an HTML document."""

    def __init__(self) -> None:
        super().__init__()

        self.sources: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag != "script":
            return

        for name, value in attrs:
            if name == "src" and value:
                self.sources.append(value)


def require(
    condition: bool,
    message: str,
) -> None:
    if not condition:
        raise RuntimeError(message)


def request(
    port: int,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
) -> tuple[
    int,
    dict[str, str],
    bytes,
]:
    """Perform a bounded local HTTP acceptance request."""

    connection = HTTPConnection(
        "127.0.0.1",
        port,
        timeout=180,
    )

    try:
        connection.request(
            method,
            path,
            headers=headers or {},
        )

        response = connection.getresponse()

        return (
            response.status,
            {name.lower(): value for name, value in response.getheaders()},
            response.read(),
        )

    finally:
        connection.close()


def json_object(
    body: bytes,
) -> dict[str, Any]:
    payload = json.loads(body)

    if not isinstance(payload, dict):
        raise TypeError("Expected JSON object response.")

    return payload


def successful_json(
    port: int,
    path: str,
) -> dict[str, Any]:
    status, headers, body = request(
        port,
        path,
    )

    require(
        status == 200,
        f"HTTP acceptance failed: {path} ({status}).",
    )

    require(
        headers.get(
            "content-type",
            "",
        ).startswith("application/json"),
        "Unexpected API content type.",
    )

    return json_object(body)


def run_smoke(
    root: Path,
    historical_dir: Path | None = None,
) -> dict[str, Any]:
    """Exercise the compiled React application and local research API."""

    from f1_rsai.dashboard.dashboard_demo import (
        build_demo_history,
    )
    from f1_rsai.dashboard.dashboard_server import (
        create_dashboard_server,
    )

    root = root.resolve()

    static_dir = root / "frontend" / "dist"

    canonical_dir = (
        historical_dir
        if historical_dir is not None
        else root / "data" / "processed" / "fastf1" / "canonical"
    )

    require(
        (static_dir / "index.html").is_file(),
        "Compiled frontend is missing.",
    )

    view, histories = build_demo_history()

    anchors = {history.driver_id: history.fingerprint() for history in histories}

    with create_dashboard_server(
        view,
        histories,
        expected_history_fingerprints=anchors,
        expected_view_fingerprint=view.fingerprint(),
        port=0,
        static_dir=static_dir,
        historical_dir=canonical_dir,
    ) as server:
        worker = Thread(
            target=server.serve_forever,
            daemon=True,
        )

        worker.start()

        try:
            port = server.server_port

            health = successful_json(
                port,
                "/api/health",
            )

            metrics = successful_json(
                port,
                "/api/metrics",
            )

            require(
                metrics.get("deployment_authorized") is False,
                "Operational metrics authorization mismatch.",
            )

            status, headers, page = request(
                port,
                "/historical",
            )

            require(
                status == 200,
                "Compiled historical page unavailable.",
            )

            require(
                headers.get(
                    "content-type",
                    "",
                ).startswith("text/html"),
                "Unexpected frontend content type.",
            )

            require(
                headers.get("x-content-type-options") == "nosniff",
                "Missing static security header.",
            )

            require(
                headers.get("connection") == "close",
                "Connection lifecycle header missing.",
            )

            parser = _ScriptSources()

            parser.feed(page.decode("utf-8"))

            require(
                bool(parser.sources),
                "Compiled JavaScript entrypoint missing.",
            )

            asset_count = 0

            for source in parser.sources:
                parsed = urlsplit(source)

                require(
                    not (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment),
                    "External script reference is prohibited.",
                )

                asset_path = "/" + parsed.path.removeprefix("./").lstrip("/")

                code, _, asset = request(
                    port,
                    asset_path,
                )

                require(
                    code == 200 and bool(asset),
                    "Compiled JavaScript asset unavailable.",
                )

                asset_count += 1

            synthetic = successful_json(
                port,
                "/api/catalog",
            )

            require(
                synthetic.get("deployment_authorized") is False,
                "Synthetic catalog authorization mismatch.",
            )

            historical = successful_json(
                port,
                "/api/historical/catalog",
            )

            reference = next(
                (
                    row
                    for row in historical["sessions"]
                    if row["season"] == 2024
                    and row["round_number"] == 4
                    and row["source"] == "fastf1"
                ),
                None,
            )

            if not isinstance(reference, dict):
                raise TypeError("Validated 2024 Japanese GP " "reference archive is unavailable.")

            digest = reference["digest"]

            if not isinstance(digest, str):
                raise TypeError("Invalid historical reference digest.")

            session = successful_json(
                port,
                "/api/historical/session?" + urlencode({"digest": digest}),
            )

            require(
                session["digest"] == digest,
                "Historical session identity mismatch.",
            )

            require(
                len(session["drivers"]) == 20,
                "Historical reference driver count mismatch.",
            )

            replay_path = "/api/historical/replay?" + urlencode(
                {
                    "digest": digest,
                    "lap": 5,
                }
            )

            first = successful_json(
                port,
                replay_path,
            )

            second = successful_json(
                port,
                replay_path,
            )

            require(
                first == second,
                "Cached replay result changed.",
            )

            require(
                first.get("historical_availability_measured") is False,
                "Historical availability provenance mismatch.",
            )

            counterfactual = successful_json(
                port,
                "/api/historical/counterfactual?"
                + urlencode(
                    {
                        "digest": digest,
                        "driver_id": "norris",
                        "lap": 15,
                    }
                ),
            )

            require(
                counterfactual.get("eligible") is True,
                "Reference counterfactual unavailable.",
            )

            require(
                counterfactual.get("deployment_authorized") is False,
                "Counterfactual authorization mismatch.",
            )

            require(
                "actual_historical_result" in counterfactual and "report" in counterfactual,
                "Historical and simulated results " "are not separately represented.",
            )

            require(
                request(
                    port,
                    "/api/catalog",
                    method="POST",
                )[0]
                == 405,
                "Read-only HTTP contract failed.",
            )

            require(
                request(
                    port,
                    "/api/catalog",
                    headers={"Origin": "https://example.invalid"},
                )[0]
                == 403,
                "Local origin validation failed.",
            )

            require(
                request(
                    port,
                    "/assets/../secret.json",
                )[0]
                == 404,
                "Static containment verification failed.",
            )

            final_metrics = successful_json(
                port,
                "/api/metrics",
            )

            require(
                final_metrics["caches"]["frames"]["hits"] >= 1,
                "Replay cache did not record a hit.",
            )

            return {
                "status": "passed",
                "deployment_authorized": False,
                "health_available": isinstance(
                    health,
                    dict,
                ),
                "compiled_frontend": True,
                "javascript_assets_verified": asset_count,
                "historical_reference": (reference["event_name"]),
                "historical_digest": digest,
                "historical_drivers": 20,
                "historical_replay_identical": True,
                "counterfactual_verified": True,
                "read_only_verified": True,
                "origin_policy_verified": True,
                "static_containment_verified": True,
                "cache_hits_verified": True,
            }

        finally:
            server.shutdown()

            worker.join(timeout=10)


def main(
    argv: Sequence[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "command",
        choices=(
            "manifest",
            "smoke",
        ),
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=repository_root(),
    )

    parser.add_argument(
        "--historical-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args(argv)

    if args.command == "manifest":
        payload = build_reproducibility_manifest(
            args.root,
            args.historical_dir,
        )

    else:
        payload = run_smoke(
            args.root,
            args.historical_dir,
        )

    print(
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=True,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
