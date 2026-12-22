"""Regression tests for the consolidated Phase 5 verifier."""

import importlib.util
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUNNER_PATH = PROJECT_ROOT / "experiments" / "verify_phase5.py"


@pytest.fixture(scope="module")
def runner():
    specification = importlib.util.spec_from_file_location(
        "phase5_verification_runner",
        RUNNER_PATH,
    )

    assert specification is not None
    assert specification.loader is not None

    module = importlib.util.module_from_spec(specification)

    sys.modules[specification.name] = module

    specification.loader.exec_module(module)

    return module


def test_verifier_inventory(runner):
    assert len(runner.VERIFIERS) == 18


def test_unique_verifiers(runner):
    assert len(set(runner.VERIFIERS)) == len(runner.VERIFIERS)


def test_all_verifiers_exist(runner):
    for name in runner.VERIFIERS:
        assert (runner.PROJECT_ROOT / "experiments" / name).is_file()


def test_project_root(runner):
    assert runner.PROJECT_ROOT == PROJECT_ROOT


def test_success_result(runner):
    result = runner.VerificationResult(
        name="example.py",
        return_code=0,
        elapsed_seconds=1.0,
    )

    assert result.passed is True


def test_failure_result(runner):
    result = runner.VerificationResult(
        name="example.py",
        return_code=1,
        elapsed_seconds=1.0,
    )

    assert result.passed is False


def test_missing_verifier(runner):
    result = runner.run_verifier("nonexistent_phase5_verifier.py")

    assert result.passed is False
    assert result.return_code == 2


def test_verifier_uses_current_python(
    runner,
    monkeypatch,
):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))

        return CompletedProcess(
            args=command,
            returncode=0,
        )

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        fake_run,
    )

    result = runner.run_verifier(runner.VERIFIERS[0])

    assert result.passed is True

    command, kwargs = calls[0]

    assert command[0] == sys.executable
    assert command[1] == "-u"
    assert kwargs["cwd"] == PROJECT_ROOT
    assert kwargs["check"] is False


def test_verifier_preserves_failure_code(
    runner,
    monkeypatch,
):
    def fake_run(command, **kwargs):
        return CompletedProcess(
            args=command,
            returncode=7,
        )

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        fake_run,
    )

    result = runner.run_verifier(runner.VERIFIERS[0])

    assert result.return_code == 7
    assert result.passed is False


def test_list_mode(
    runner,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_phase5.py", "--list"],
    )

    assert runner.main() == 0

    output = capsys.readouterr().out

    for name in runner.VERIFIERS:
        assert name in output


def test_successful_execution(
    runner,
    monkeypatch,
):
    executed = []

    def fake_verifier(name):
        executed.append(name)

        return runner.VerificationResult(
            name=name,
            return_code=0,
            elapsed_seconds=0.0,
        )

    monkeypatch.setattr(
        runner,
        "run_verifier",
        fake_verifier,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_phase5.py"],
    )

    assert runner.main() == 0

    assert tuple(executed) == runner.VERIFIERS


def test_failure_does_not_stop_default_execution(
    runner,
    monkeypatch,
):
    executed = []

    def fake_verifier(name):
        executed.append(name)

        return runner.VerificationResult(
            name=name,
            return_code=1,
            elapsed_seconds=0.0,
        )

    monkeypatch.setattr(
        runner,
        "run_verifier",
        fake_verifier,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_phase5.py"],
    )

    assert runner.main() == 1

    assert tuple(executed) == runner.VERIFIERS


def test_fail_fast(
    runner,
    monkeypatch,
):
    executed = []

    def fake_verifier(name):
        executed.append(name)

        return runner.VerificationResult(
            name=name,
            return_code=1,
            elapsed_seconds=0.0,
        )

    monkeypatch.setattr(
        runner,
        "run_verifier",
        fake_verifier,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_phase5.py", "--fail-fast"],
    )

    assert runner.main() == 1

    assert len(executed) == 1


def test_keyboard_interrupt(
    runner,
    monkeypatch,
):
    def interrupted_verifier(name):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        runner,
        "run_verifier",
        interrupted_verifier,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_phase5.py"],
    )

    assert runner.main() == 130


def test_success_summary(
    runner,
    capsys,
):
    results = tuple(
        runner.VerificationResult(
            name=name,
            return_code=0,
            elapsed_seconds=0.1,
        )
        for name in runner.VERIFIERS
    )

    runner.print_summary(
        results,
        1.8,
    )

    output = capsys.readouterr().out

    assert "PHASE 5 OFFLINE VERIFICATION PASSED" in output

    assert "Deployment authorization is not established." in output


def test_incomplete_summary(
    runner,
    capsys,
):
    runner.print_summary(
        (),
        0.0,
    )

    output = capsys.readouterr().out

    assert "PHASE 5 OFFLINE VERIFICATION INCOMPLETE" in output
