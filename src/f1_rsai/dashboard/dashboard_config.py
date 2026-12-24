"""Validated local dashboard launch configuration."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from f1_rsai.data.filesystem_safety import (
    ensure_regular_file,
    ensure_safe_ancestry,
    normalize_directory_path,
)

DashboardProfile = Literal["studio", "standard"]

ENV_PREFIX = "F1_RSAI_DASHBOARD_"

MAX_CONFIG_BYTES = 64 * 1024

DEFAULT_PORT = 8765

PROJECT_ROOT = Path(__file__).resolve().parents[3]

_FIELDS = {
    "PORT": "port",
    "PROFILE": "profile",
    "LEGACY_UI": "legacy_ui",
    "STATIC_DIR": "static_dir",
    "HISTORICAL_DIR": "historical_dir",
}


class DashboardConfigurationError(ValueError):
    """Configuration could not be resolved safely."""


@dataclass(frozen=True, slots=True)
class DashboardRuntimeConfig:
    """Immutable effective dashboard runtime configuration."""

    port: int

    profile: DashboardProfile

    legacy_ui: bool

    static_dir: Path | None

    historical_dir: Path

    sources: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, object]:
        """Return effective configuration without launching the engine."""

        return {
            "host": "127.0.0.1",
            "port": self.port,
            "profile": self.profile,
            "legacy_ui": self.legacy_ui,
            "ui_mode": ("compiled" if self.static_dir is not None else "embedded"),
            "static_dir": (None if self.static_dir is None else str(self.static_dir)),
            "historical_dir": str(self.historical_dir),
            "read_only": True,
            "deployment_authorized": False,
            "sources": dict(self.sources),
        }


def _path(
    value: object,
    base: Path,
    field: str,
) -> Path:
    """Resolve a configuration path relative to its source."""

    if isinstance(value, Path):
        path = value

    elif isinstance(value, str) and value.strip():
        path = Path(value)

    else:
        raise DashboardConfigurationError(f"{field} must be a nonempty path.")

    try:
        expanded = path.expanduser()

        return expanded if expanded.is_absolute() else base / expanded

    except (
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise DashboardConfigurationError(f"Invalid {field} path.") from exc


def _read_document(
    path: Path,
) -> dict[str, object]:
    """Read a bounded TOML configuration document."""

    try:
        ensure_safe_ancestry(path)
        ensure_regular_file(path)

        with path.open("rb") as stream:
            data = stream.read(MAX_CONFIG_BYTES + 1)

    except (
        OSError,
        ValueError,
    ) as exc:
        raise DashboardConfigurationError("Unable to read dashboard configuration.") from exc

    if len(data) > MAX_CONFIG_BYTES:
        raise DashboardConfigurationError("Configuration file exceeds the size limit.")

    try:
        document = tomllib.loads(data.decode("utf-8-sig"))

    except (
        ValueError,
        RecursionError,
    ) as exc:
        raise DashboardConfigurationError("Invalid dashboard TOML configuration.") from exc

    if set(document) != {"dashboard"} or not isinstance(
        document["dashboard"],
        dict,
    ):
        raise DashboardConfigurationError("Expected exactly one [dashboard] configuration table.")

    section = cast(
        dict[str, object],
        document["dashboard"],
    )

    if set(section) - set(_FIELDS.values()):
        raise DashboardConfigurationError("Unknown dashboard configuration key.")

    return section


def _port(
    value: object,
    source: str,
) -> int:
    """Validate a configured local HTTP port."""

    if source == "environment" and isinstance(value, str):
        if not value.isascii() or not value.isdecimal() or len(value) > 5:
            raise DashboardConfigurationError("Environment port must be a decimal integer.")

        value = int(value)

    if type(value) is not int or not 0 <= value <= 65535:
        raise DashboardConfigurationError("port must be an integer between 0 and 65535.")

    return value


def _profile(
    value: object,
) -> DashboardProfile:
    """Validate the synthetic simulation profile."""

    if value == "standard":
        return "standard"

    if value == "studio":
        return "studio"

    raise DashboardConfigurationError("profile must be standard or studio.")


def _legacy(
    value: object,
    source: str,
) -> bool:
    """Validate a legacy interface preference."""

    if source == "environment" and isinstance(value, str):
        if value.lower() in {
            "true",
            "1",
        }:
            return True

        if value.lower() in {
            "false",
            "0",
        }:
            return False

    if type(value) is not bool:
        raise DashboardConfigurationError("legacy_ui must be a boolean.")

    return value


def _directory(
    value: object,
    base: Path,
    field: str,
) -> Path:
    """Validate an explicitly configured directory."""

    try:
        path = normalize_directory_path(
            _path(
                value,
                base,
                field,
            )
        )

        if not path.is_dir():
            raise DashboardConfigurationError(f"{field} must be an existing directory.")

        if field == "static_dir":
            index = path / "index.html"

            ensure_safe_ancestry(index)
            ensure_regular_file(index)

        return path

    except (
        OSError,
        ValueError,
    ) as exc:
        raise DashboardConfigurationError(f"Invalid {field} directory.") from exc


def load_dashboard_config(
    *,
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    port: int | None = None,
    profile: str | None = None,
    legacy_ui: bool | None = None,
    static_dir: Path | None = None,
    historical_dir: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> DashboardRuntimeConfig:
    """Resolve CLI > environment > TOML > checkout defaults."""

    environment = os.environ if environ is None else environ

    cwd = Path.cwd()

    root = project_root.resolve()

    allowed = {ENV_PREFIX + name for name in _FIELDS} | {ENV_PREFIX + "CONFIG"}

    if any(key.startswith(ENV_PREFIX) and key not in allowed for key in environment):
        raise DashboardConfigurationError("Unknown dashboard environment variable.")

    values: dict[
        str,
        tuple[object, str, Path],
    ] = {
        "port": (
            DEFAULT_PORT,
            "default",
            cwd,
        ),
        "profile": (
            "studio",
            "default",
            cwd,
        ),
        "legacy_ui": (
            False,
            "default",
            cwd,
        ),
        "static_dir": (
            None,
            "default",
            root,
        ),
        "historical_dir": (
            None,
            "default",
            root,
        ),
    }

    # --------------------------------------------------------
    # TOML configuration
    # --------------------------------------------------------

    selected: object = (
        config_path if config_path is not None else environment.get(ENV_PREFIX + "CONFIG")
    )

    if selected is not None:
        path = _path(
            selected,
            cwd,
            "config",
        )

        for field, value in _read_document(path).items():
            values[field] = (
                value,
                "file",
                path.parent,
            )

    # --------------------------------------------------------
    # Environment variable overrides
    # --------------------------------------------------------

    for suffix, field in _FIELDS.items():
        key = ENV_PREFIX + suffix

        if key in environment:
            values[field] = (
                environment[key],
                "environment",
                cwd,
            )

    # --------------------------------------------------------
    # Explicit command-line overrides
    # --------------------------------------------------------

    overrides = {
        "port": port,
        "profile": profile,
        "legacy_ui": legacy_ui,
        "static_dir": static_dir,
        "historical_dir": historical_dir,
    }

    for field, value in overrides.items():
        if value is not None:
            values[field] = (
                value,
                "cli",
                cwd,
            )

    # --------------------------------------------------------
    # Validate effective runtime options
    # --------------------------------------------------------

    port_value, port_source, _ = values["port"]

    legacy_value, legacy_source, _ = values["legacy_ui"]

    effective_port = _port(
        port_value,
        port_source,
    )

    effective_profile = _profile(values["profile"][0])

    effective_legacy = _legacy(
        legacy_value,
        legacy_source,
    )

    static_value, static_source, static_base = values["static_dir"]

    history_value, _, history_base = values["historical_dir"]

    effective_static: Path | None = None

    # Preserve the existing behavior that explicit legacy
    # mode takes precedence over compiled frontend selection.

    if effective_legacy:
        static_source = "legacy_ui"

    elif static_value is not None:
        effective_static = _directory(
            static_value,
            static_base,
            "static_dir",
        )

    else:
        candidate = root / "frontend" / "dist"

        if (candidate / "index.html").is_file():
            effective_static = _directory(
                candidate,
                root,
                "static_dir",
            )

    effective_history = (
        root / "data" / "processed" / "fastf1" / "canonical"
        if history_value is None
        else _directory(
            history_value,
            history_base,
            "historical_dir",
        )
    )

    # Prevent historical content from being placed beneath
    # the configured public frontend asset directory.

    if effective_static is not None and (
        effective_history.is_relative_to(effective_static)
        or effective_static.is_relative_to(effective_history)
    ):
        raise DashboardConfigurationError("Static and historical directories must not overlap.")

    sources = tuple(
        (
            field,
            static_source if field == "static_dir" else values[field][1],
        )
        for field in sorted(values)
    )

    return DashboardRuntimeConfig(
        port=effective_port,
        profile=effective_profile,
        legacy_ui=effective_legacy,
        static_dir=effective_static,
        historical_dir=effective_history,
        sources=sources,
    )
