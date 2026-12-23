"""Offline acceptance checks for fitted multi-compound integration."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    print("=" * 72)
    print("F1-RSAI PHASE 6.6B - MULTI-COMPOUND INTEGRATION")
    print("=" * 72)

    print("Evidence: fitted synthetic compound and hierarchy models")
    print("Reference translation: fitted age five to age one")
    print()

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/modeling/test_pit_compound_integration.py",
            "-v",
            "--tb=short",
        ],
        cwd=ROOT,
        check=False,
    )

    if completed.returncode != 0:
        raise SystemExit(completed.returncode)

    print()
    print("=" * 72)
    print("MULTI-COMPOUND INTEGRATION CHECKS PASSED")
    print("Historical compound validation: NOT ESTABLISHED")
    print("Historical strategy acceptance: NOT ESTABLISHED")
    print("Deployment authorization: NOT GRANTED")
    print("=" * 72)


if __name__ == "__main__":
    main()
