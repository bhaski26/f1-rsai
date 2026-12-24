"""Execute and record the final offline Phase 11 acceptance gate."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

README = ROOT / "README.md"

DOCUMENT = ROOT / "docs" / "PHASE_11_OPERATIONAL_READINESS.md"

BEGIN = "<!-- PHASE11_ACCEPTANCE_BEGIN -->"

END = "<!-- PHASE11_ACCEPTANCE_END -->"


PUBLICATION_FILES = (
    "README.md",
    "config/dashboard.example.toml",
    "docs/PHASE_11_OPERATIONAL_READINESS.md",
    "launch_dashboard.cmd",
    "build_dashboard.cmd",
    "scripts/phase11_acceptance.py",
    "src/f1_rsai/dashboard/dashboard_archive.py",
    "src/f1_rsai/dashboard/dashboard_cache.py",
    "src/f1_rsai/dashboard/dashboard_config.py",
    "src/f1_rsai/dashboard/dashboard_diagnostics.py",
    "src/f1_rsai/dashboard/dashboard_historical.py",
    "src/f1_rsai/dashboard/dashboard_library.py",
    "src/f1_rsai/dashboard/dashboard_operations.py",
    "src/f1_rsai/dashboard/dashboard_security.py",
    "src/f1_rsai/dashboard/dashboard_server.py",
    "tests/modeling/test_race_dashboard_archive.py",
    "tests/modeling/test_race_dashboard_cache.py",
    "tests/modeling/test_race_dashboard_config.py",
    "tests/modeling/test_race_dashboard_diagnostics.py",
    "tests/modeling/test_race_dashboard_library.py",
    "tests/modeling/test_race_dashboard_library_refresh.py",
    "tests/modeling/test_race_dashboard_server.py",
    "tests/modeling/test_race_phase11_acceptance.py",
)


def executable(
    name: str,
) -> str:
    resolved = shutil.which(name)

    if resolved is None:
        raise RuntimeError(f"Required executable is missing: {name}")

    return resolved


def child_environment() -> dict[str, str]:
    environment = os.environ.copy()

    environment["PYTHONUTF8"] = "1"

    environment["NO_COLOR"] = "1"

    return environment


def run(
    title: str,
    command: list[str],
) -> list[str]:
    """Stream command output and retain its final summary lines."""

    print(
        f"\n=== {title} ===",
        flush=True,
    )

    tail: deque[str] = deque(maxlen=200)

    with subprocess.Popen(
        command,
        cwd=ROOT,
        env=child_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        if process.stdout is None:
            raise RuntimeError("Unable to capture verification output.")

        for line in process.stdout:
            print(
                line,
                end="",
                flush=True,
            )

            tail.append(line.rstrip())

        status = process.wait()

    if status != 0:
        raise RuntimeError(f"{title} failed with exit code {status}.")

    return list(tail)


def python_module(
    title: str,
    module: str,
    *arguments: str,
) -> list[str]:
    return run(
        title,
        [
            sys.executable,
            "-m",
            module,
            *arguments,
        ],
    )


def npm(
    title: str,
    arguments: str,
) -> list[str]:
    if os.name == "nt":
        command = [
            executable("cmd.exe"),
            "/d",
            "/c",
            "npm --prefix frontend " + arguments,
        ]

    else:
        command = [
            executable("npm"),
            "--prefix",
            "frontend",
            *arguments.split(),
        ]

    return run(
        title,
        command,
    )


def git(
    title: str,
    *arguments: str,
) -> list[str]:
    return run(
        title,
        [
            executable("git"),
            *arguments,
        ],
    )


def git_output(
    *arguments: str,
) -> str:
    result = subprocess.run(
        [
            executable("git"),
            *arguments,
        ],
        cwd=ROOT,
        env=child_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )

    return result.stdout


def require_clean_staging() -> None:
    result = subprocess.run(
        [
            executable("git"),
            "diff",
            "--cached",
            "--quiet",
        ],
        cwd=ROOT,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "The staging area already contains changes. " "Review them before publication."
        )


def require_publication_branch() -> None:
    branch = git_output(
        "branch",
        "--show-current",
    ).strip()

    if branch != "main":
        raise RuntimeError("Final publication requires the main branch.")

    ahead = git_output(
        "rev-list",
        "--count",
        "origin/main..HEAD",
    ).strip()

    if ahead != "0":
        raise RuntimeError("Existing unpublished commits require review.")


def require_publication_scope() -> None:
    changed = {
        name
        for name in git_output(
            "diff",
            "--name-only",
            "-z",
            "HEAD",
        ).split("\0")
        if name
    }

    unexpected = changed - set(PUBLICATION_FILES)

    if unexpected:
        raise RuntimeError(
            "Unexpected tracked publication candidates: " + ", ".join(sorted(unexpected))
        )


def regression_summary(
    lines: list[str],
) -> str:
    for line in reversed(lines):
        normalized = line.strip(" =")

        if (
            re.search(
                r"\b\d[\d,]* passed\b",
                normalized,
            )
            and " in " in normalized
        ):
            return normalized

    raise RuntimeError("Full regression passed but its " "summary could not be identified.")


def frontend_summary(
    lines: list[str],
) -> str:
    for line in reversed(lines):
        normalized = re.sub(
            r"\x1b\[[0-?]*[ -/]*[@-~]",
            "",
            line,
        ).strip()

        if normalized.startswith("Tests") and "passed" in normalized:
            return normalized

    return "Vitest command completed successfully; " "test count not extracted."


def final_json(
    lines: list[str],
) -> dict[str, Any]:
    for line in reversed(lines):
        try:
            value = json.loads(line)

        except json.JSONDecodeError:
            continue

        if isinstance(value, dict):
            return value

    raise RuntimeError("Expected operational JSON result unavailable.")


def update_marked_section(
    source: str,
    block: str,
) -> str:
    pattern = re.escape(BEGIN) + r".*?" + re.escape(END)

    replacement = BEGIN + "\n\n" + block.strip() + "\n\n" + END

    if BEGIN in source or END in source:
        updated, count = re.subn(
            pattern,
            lambda _: replacement,
            source,
            flags=re.DOTALL,
        )

        if count != 1:
            raise RuntimeError("Acceptance documentation markers " "are inconsistent.")

        return updated

    return source.rstrip() + "\n\n" + replacement + "\n"


def record_acceptance(
    python_result: str,
    frontend_result: str,
    reproducibility: dict[str, Any],
) -> None:
    reference = reproducibility["reproducibility_fingerprint"]

    block = (
        "- Full Python regression: " + python_result + ".\n"
        "- Frontend regression: " + frontend_result + ".\n"
        "- Ruff: passed.\n"
        "- Black: passed.\n"
        "- Mypy: passed.\n"
        "- Python dependency integrity: passed.\n"
        "- Frontend typecheck: passed.\n"
        "- Frontend lint: passed.\n"
        "- Compiled frontend build: passed.\n"
        "- Full npm dependency audit: passed.\n"
        "- Production npm dependency audit: passed.\n"
        "- Compiled application HTTP smoke test: passed.\n"
        "- Historical reference replay: verified.\n"
        "- Reference counterfactual: verified.\n"
        "- Local transport security: verified.\n"
        "- Reproducibility fingerprint: `" + str(reference) + "`.\n"
        "- Git diff integrity: passed.\n"
        "- Offline Phase 11 research readiness: accepted.\n"
        "- Authenticated online acquisition: deferred; "
        "not verified.\n"
        "- Production deployment authorization: false."
    )

    documentation = DOCUMENT.read_text(encoding="utf-8-sig")

    documentation = update_marked_section(
        documentation,
        block,
    )

    DOCUMENT.write_text(
        documentation.rstrip() + "\n",
        encoding="utf-8",
    )

    readme = README.read_text(encoding="utf-8-sig")

    readme = re.sub(
        r"(?m)^\*\*Current phase:[^\n]*$",
        "**Current phase: Phase 11 - Offline operational " "research readiness accepted**",
        readme,
    )

    readme = re.sub(
        r"(?m)^\|\s*11\s*\|[^\n]*$",
        "| 11 | Operational readiness and application engineering "
        "| Offline accepted; online acquisition deferred |",
        readme,
    )

    readme_block = (
        "## Phase 11 Acceptance\n\n"
        "The local research application has passed "
        "the offline operational acceptance gate.\n\n" + block + "\n\n"
        "Engineering documentation: "
        "[Phase 11](docs/PHASE_11_OPERATIONAL_READINESS.md).\n\n"
        "Launch with `launch_dashboard.cmd`."
    )

    readme = update_marked_section(
        readme,
        readme_block,
    )

    README.write_text(
        readme.rstrip() + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--publish",
        action="store_true",
        help="Commit and push only after all checks pass.",
    )

    args = parser.parse_args()

    require_clean_staging()

    if args.publish:
        require_publication_branch()

    require_publication_scope()

    for filename in PUBLICATION_FILES:
        if not (ROOT / filename).is_file():
            raise RuntimeError(f"Required publication file missing: " f"{filename}")

    python_module(
        "Scoped Ruff fixes",
        "ruff",
        "check",
        "src/f1_rsai/dashboard",
        "tests/modeling/test_race_phase11_acceptance.py",
        "scripts/phase11_acceptance.py",
        "--fix",
    )

    python_module(
        "Scoped Black formatting",
        "black",
        "src/f1_rsai/dashboard",
        "tests/modeling/test_race_phase11_acceptance.py",
        "scripts/phase11_acceptance.py",
    )

    python_module(
        "Repository Ruff",
        "ruff",
        "check",
        ".",
    )

    python_module(
        "Repository Black",
        "black",
        "--check",
        ".",
    )

    python_module(
        "Strict Mypy",
        "mypy",
        "src",
    )

    python_module(
        "Python dependency integrity",
        "pip",
        "check",
    )

    git(
        "Register publication candidates",
        "add",
        "-N",
        "--",
        *PUBLICATION_FILES,
    )

    require_publication_scope()

    git(
        "Git diff integrity",
        "diff",
        "--check",
    )

    npm(
        "Frontend typecheck",
        "run typecheck",
    )

    npm(
        "Frontend lint",
        "run lint",
    )

    frontend_lines = npm(
        "Frontend regression",
        "run test",
    )

    frontend_result = frontend_summary(frontend_lines)

    npm(
        "Production frontend build",
        "run build",
    )

    npm(
        "Full npm dependency audit",
        "audit --audit-level=low",
    )

    npm(
        "Production npm dependency audit",
        "audit --omit=dev --audit-level=low",
    )

    python_lines = python_module(
        "Full unfiltered Python regression",
        "pytest",
        "-q",
        "-rs",
        "--tb=short",
    )

    python_result = regression_summary(python_lines)

    smoke_lines = python_module(
        "Compiled application HTTP smoke test",
        "f1_rsai.dashboard.dashboard_operations",
        "smoke",
    )

    smoke = final_json(smoke_lines)

    if smoke.get("status") != "passed":
        raise RuntimeError("Operational smoke test did not pass.")

    manifest_lines = python_module(
        "Offline reproducibility manifest",
        "f1_rsai.dashboard.dashboard_operations",
        "manifest",
    )

    reproducibility = final_json(manifest_lines)

    reference = reproducibility.get("reproducibility_fingerprint")

    if not isinstance(reference, str) or len(reference) != 64:
        raise RuntimeError("Invalid reproducibility fingerprint.")

    git(
        "Post-regression diff integrity",
        "diff",
        "--check",
    )

    require_publication_scope()

    record_acceptance(
        python_result,
        frontend_result,
        reproducibility,
    )

    git(
        "Final documentation integrity",
        "diff",
        "--check",
    )

    print(
        "\n=== PHASE 11 OFFLINE ACCEPTANCE PASSED ===",
        flush=True,
    )

    print(
        "Python regression: " + python_result,
        flush=True,
    )

    print(
        "Frontend regression: " + frontend_result,
        flush=True,
    )

    print(
        "Reproducibility fingerprint: " + reference,
        flush=True,
    )

    print(
        "Authenticated online acquisition: deferred.",
        flush=True,
    )

    print(
        "Production deployment authorization: false.",
        flush=True,
    )

    if args.publish:
        require_clean_staging()

        require_publication_scope()

        git(
            "Stage Phase 11 publication",
            "add",
            "--",
            *PUBLICATION_FILES,
        )

        git(
            "Staged diff integrity",
            "diff",
            "--cached",
            "--check",
        )

        git(
            "Publication summary",
            "--no-pager",
            "diff",
            "--cached",
            "--stat",
        )

        git(
            "Commit accepted Phase 11 offline readiness",
            "commit",
            "-m",
            "Complete Phase 11 offline operational readiness and research safeguards",
        )

        git(
            "Publish accepted Phase 11",
            "push",
            "origin",
            "main",
        )

    git(
        "Final repository status",
        "status",
        "-sb",
    )

    git(
        "Latest repository commit",
        "log",
        "-1",
        "--oneline",
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except (
        RuntimeError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        print(
            f"Phase 11 acceptance stopped: {error}",
            file=sys.stderr,
        )

        raise SystemExit(1) from error
