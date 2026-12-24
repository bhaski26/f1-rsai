"""Phase 11.1 runtime configuration and CLI acceptance tests."""

import json
import os
from pathlib import Path

import pytest

from f1_rsai.dashboard.dashboard_config import (
    ENV_PREFIX,
    MAX_CONFIG_BYTES,
    DashboardConfigurationError,
    load_dashboard_config,
)
from f1_rsai.dashboard.dashboard_server import main


def write_config(
    directory: Path,
    content: str,
) -> Path:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "dashboard.toml"

    path.write_text(
        content,
        encoding="utf-8",
    )

    return path


def make_frontend(
    directory: Path,
) -> Path:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    (directory / "index.html").write_text(
        "<!doctype html><div>Test frontend</div>",
        encoding="utf-8",
    )

    return directory


def test_default_configuration_preserves_existing_behavior(
    tmp_path: Path,
) -> None:
    config = load_dashboard_config(
        environ={},
        project_root=tmp_path,
    )

    assert config.port == 8765

    assert config.profile == "studio"

    assert config.legacy_ui is False

    assert config.static_dir is None

    assert config.historical_dir == (
        tmp_path.resolve() / "data" / "processed" / "fastf1" / "canonical"
    )

    payload = config.as_dict()

    assert payload["host"] == "127.0.0.1"

    assert payload["read_only"] is True

    assert payload["deployment_authorized"] is False


def test_default_compiled_frontend_discovery(
    tmp_path: Path,
) -> None:
    frontend = make_frontend(tmp_path / "frontend" / "dist")

    config = load_dashboard_config(
        environ={},
        project_root=tmp_path,
    )

    assert config.static_dir == frontend.resolve()

    assert config.as_dict()["ui_mode"] == "compiled"


def test_cli_environment_file_default_precedence(
    tmp_path: Path,
) -> None:
    path = write_config(
        tmp_path,
        """[dashboard]
port = 9000
profile = "standard"
legacy_ui = true
""",
    )

    config = load_dashboard_config(
        config_path=path,
        environ={
            ENV_PREFIX + "PORT": "9001",
            ENV_PREFIX + "PROFILE": "studio",
        },
        port=0,
        legacy_ui=False,
        project_root=tmp_path,
    )

    assert config.port == 0

    assert config.profile == "studio"

    assert config.legacy_ui is False

    sources = dict(config.sources)

    assert sources["port"] == "cli"

    assert sources["profile"] == "environment"

    assert sources["legacy_ui"] == "cli"

    file_only = load_dashboard_config(
        config_path=path,
        environ={},
        project_root=tmp_path,
    )

    assert file_only.port == 9000

    assert file_only.profile == "standard"

    assert file_only.legacy_ui is True


def test_file_relative_paths_resolve_from_configuration_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontend = make_frontend(tmp_path / "dist")

    historical = tmp_path / "canonical"

    historical.mkdir()

    path = write_config(
        tmp_path / "settings",
        """[dashboard]
static_dir = "../dist"
historical_dir = "../canonical"
""",
    )

    monkeypatch.chdir(tmp_path / "settings")

    configuration = load_dashboard_config(
        config_path=path,
        environ={},
        project_root=tmp_path,
    )

    assert configuration.static_dir == frontend.resolve()

    assert configuration.historical_dir == historical.resolve()


def test_environment_config_selection_and_cli_override(
    tmp_path: Path,
) -> None:
    path = write_config(
        tmp_path,
        """[dashboard]
profile = "standard"
""",
    )

    selected = load_dashboard_config(
        environ={
            ENV_PREFIX + "CONFIG": str(path),
        },
        project_root=tmp_path,
    )

    assert selected.profile == "standard"

    overridden = load_dashboard_config(
        config_path=path,
        environ={
            ENV_PREFIX + "CONFIG": str(tmp_path / "missing.toml"),
        },
        project_root=tmp_path,
    )

    assert overridden.profile == "standard"


def test_legacy_interface_overrides_compiled_frontend(
    tmp_path: Path,
) -> None:
    make_frontend(tmp_path / "frontend" / "dist")

    config = load_dashboard_config(
        environ={},
        legacy_ui=True,
        project_root=tmp_path,
    )

    assert config.static_dir is None

    assert config.legacy_ui is True

    assert config.as_dict()["ui_mode"] == "embedded"


@pytest.mark.parametrize(
    ("suffix", "value"),
    [
        ("PORT", "-1"),
        ("PORT", "65536"),
        ("PORT", "invalid"),
        ("PORT", "1.5"),
        ("PROFILE", "unknown"),
        ("LEGACY_UI", "maybe"),
        ("HOST", "0.0.0.0"),
        ("DEPLOYMENT_AUTHORIZED", "true"),
        ("HISTORICAL_DIR", ""),
        ("STATIC_DIR", ""),
    ],
)
def test_invalid_environment_configuration_is_rejected(
    tmp_path: Path,
    suffix: str,
    value: str,
) -> None:
    with pytest.raises(DashboardConfigurationError):
        load_dashboard_config(
            environ={
                ENV_PREFIX + suffix: value,
            },
            project_root=tmp_path,
        )


@pytest.mark.parametrize(
    "content",
    [
        '[dashboard]\nport = "8765"\n',
        "[dashboard]\nport = true\n",
        '[dashboard]\nhost = "0.0.0.0"\n',
        "[dashboard]\ndeployment_authorized = true\n",
        "[dashboard]\nlegacy_ui = 1\n",
        "[dashboard]\nunknown = 123\n",
        "[other]\nport = 8765\n",
        "[dashboard\n",
    ],
)
def test_invalid_toml_configuration_is_rejected(
    tmp_path: Path,
    content: str,
) -> None:
    path = write_config(
        tmp_path,
        content,
    )

    with pytest.raises(DashboardConfigurationError):
        load_dashboard_config(
            config_path=path,
            environ={},
            project_root=tmp_path,
        )


def test_missing_configuration_file_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(DashboardConfigurationError):
        load_dashboard_config(
            config_path=(tmp_path / "missing.toml"),
            environ={},
            project_root=tmp_path,
        )


def test_configuration_file_size_is_bounded(
    tmp_path: Path,
) -> None:
    path = write_config(
        tmp_path,
        "#" * (MAX_CONFIG_BYTES + 1),
    )

    with pytest.raises(DashboardConfigurationError):
        load_dashboard_config(
            config_path=path,
            environ={},
            project_root=tmp_path,
        )


def test_invalid_explicit_directories_are_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(DashboardConfigurationError):
        load_dashboard_config(
            historical_dir=(tmp_path / "missing"),
            environ={},
            project_root=tmp_path,
        )

    with pytest.raises(DashboardConfigurationError):
        load_dashboard_config(
            static_dir=tmp_path,
            environ={},
            project_root=tmp_path,
        )


def test_static_and_historical_directories_cannot_overlap(
    tmp_path: Path,
) -> None:
    frontend = make_frontend(tmp_path / "frontend")

    historical = frontend / "canonical"

    historical.mkdir()

    with pytest.raises(DashboardConfigurationError):
        load_dashboard_config(
            static_dir=frontend,
            historical_dir=historical,
            environ={},
            project_root=tmp_path,
        )


def test_configuration_check_does_not_require_demo_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for key in tuple(os.environ):
        if key.startswith(ENV_PREFIX):
            monkeypatch.delenv(
                key,
                raising=False,
            )

    result = main(
        [
            "--check-config",
            "--port",
            "0",
            "--legacy-ui",
            "--historical-dir",
            str(tmp_path),
        ]
    )

    assert result == 0

    output = json.loads(capsys.readouterr().out)

    assert output["port"] == 0

    assert output["host"] == "127.0.0.1"

    assert output["ui_mode"] == "embedded"

    assert output["read_only"] is True

    assert output["deployment_authorized"] is False


def test_invalid_configuration_fails_before_simulation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for key in tuple(os.environ):
        if key.startswith(ENV_PREFIX):
            monkeypatch.delenv(
                key,
                raising=False,
            )

    monkeypatch.setenv(
        ENV_PREFIX + "HOST",
        "0.0.0.0",
    )

    with pytest.raises(SystemExit) as error:
        main(["--check-config"])

    assert error.value.code == 2

    assert "Unknown dashboard environment variable" in capsys.readouterr().err


def test_launch_still_requires_explicit_demo_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        main([])

    assert error.value.code == 2

    assert "--demo is required" in capsys.readouterr().err
