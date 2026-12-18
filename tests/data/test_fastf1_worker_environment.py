import json
import os
import subprocess
import sys

import pytest

from f1_rsai.data.fastf1_worker_environment import (
    ALLOWED_ENVIRONMENT_VARIABLES,
    build_worker_environment,
)


@pytest.mark.parametrize(
    "name",
    [
        "F1_USERNAME",
        "F1_PASSWORD",
        "FASTF1_AUTH_METHOD",
        "OPENAI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "DATABASE_URL",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PATH",
    ],
)
def test_unnecessary_environment_variables_removed(name):
    environment = build_worker_environment(
        {
            name: "test-value",
        }
    )

    assert name not in environment


@pytest.mark.parametrize(
    "name",
    sorted(ALLOWED_ENVIRONMENT_VARIABLES),
)
def test_allowed_environment_variables_preserved(name):
    environment = build_worker_environment(
        {
            name: "test-value",
        }
    )

    assert environment[name] == "test-value"


def test_windows_environment_names_normalized():
    environment = build_worker_environment(
        {
            "SystemRoot": "test-system",
            "Temp": "test-temp",
            "f1_password": "test-secret",
        }
    )

    assert environment["SYSTEMROOT"] == "test-system"
    assert environment["TEMP"] == "test-temp"

    assert "F1_PASSWORD" not in environment


def test_python_runtime_controls_enforced():
    environment = build_worker_environment(
        {
            "PYTHONNOUSERSITE": "0",
            "PYTHONDONTWRITEBYTECODE": "0",
            "PYTHONUTF8": "0",
            "PYTHONIOENCODING": "ascii",
        }
    )

    assert environment["PYTHONNOUSERSITE"] == "1"
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environment["PYTHONUTF8"] == "1"
    assert environment["PYTHONIOENCODING"] == "utf-8"


def test_source_environment_not_modified():
    source = {
        "F1_PASSWORD": "test-secret",
        "TEMP": "test-temp",
    }

    original = dict(source)

    build_worker_environment(source)

    assert source == original


def test_parent_environment_not_modified(monkeypatch):
    monkeypatch.setenv(
        "F1_PASSWORD",
        "test-secret",
    )

    environment = build_worker_environment()

    assert "F1_PASSWORD" not in environment

    assert os.environ["F1_PASSWORD"] == "test-secret"


def test_real_child_receives_restricted_environment(
    monkeypatch,
):
    secrets = (
        "F1_USERNAME",
        "F1_PASSWORD",
        "FASTF1_AUTH_METHOD",
        "F1_RSAI_TEST_SECRET",
        "PYTHONPATH",
        "HTTPS_PROXY",
    )

    for name in secrets:
        monkeypatch.setenv(
            name,
            "test-secret",
        )

    environment = build_worker_environment()

    script = f"""
import json
import os

from f1_rsai.data.fastf1_worker_bootstrap import (
    initialize_worker_dependencies,
)

initialize_worker_dependencies()

print(json.dumps({{
    name: name in os.environ
    for name in {secrets!r}
}}))
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    observed = json.loads(result.stdout)

    assert observed == {name: False for name in secrets}
