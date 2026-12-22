"""Consolidated Phase 5 tyre degradation verification."""

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VERIFIERS = (
    "verify_tyre_degradation_math.py",
    "verify_tyre_stint_extraction.py",
    "verify_tyre_features.py",
    "verify_tyre_context_adjustment.py",
    "verify_tyre_linear_model.py",
    "verify_tyre_nonlinear_model.py",
    "verify_tyre_compound_model.py",
    "verify_tyre_hierarchical_model.py",
    "verify_tyre_cliff_detection.py",
    "verify_tyre_life_estimator.py",
    "verify_tyre_uncertainty.py",
    "verify_tyre_historical_evaluation.py",
    "verify_tyre_artifact.py",
    "verify_tyre_pace_integration.py",
    "verify_tyre_compound_offsets.py",
    "verify_tyre_hierarchy_artifact.py",
    "verify_tyre_calibration_artifact.py",
    "verify_tyre_intelligence.py",
)


@dataclass(frozen=True, slots=True)
class VerificationResult:
    name: str
    return_code: int
    elapsed_seconds: float

    @property
    def passed(self) -> bool:
        return self.return_code == 0


def run_verifier(name: str) -> VerificationResult:
    path = PROJECT_ROOT / "experiments" / name

    started = time.perf_counter()

    print()
    print("=" * 80)
    print(f"RUNNING: {name}")
    print("=" * 80)

    if not path.is_file():
        print(f"ERROR: Missing verifier: {path}")

        return VerificationResult(
            name=name,
            return_code=2,
            elapsed_seconds=time.perf_counter() - started,
        )

    completed = subprocess.run(
        [
            sys.executable,
            "-u",
            str(path),
        ],
        cwd=PROJECT_ROOT,
        check=False,
    )

    result = VerificationResult(
        name=name,
        return_code=completed.returncode,
        elapsed_seconds=time.perf_counter() - started,
    )

    print()
    print(
        f"{'PASS' if result.passed else 'FAIL'}: "
        f"{result.name} "
        f"({result.elapsed_seconds:.2f}s)"
    )

    return result


def print_summary(
    results: tuple[VerificationResult, ...],
    elapsed_seconds: float,
) -> None:
    passed = sum(result.passed for result in results)

    failed = len(results) - passed

    not_run = len(VERIFIERS) - len(results)

    print()
    print("=" * 80)
    print("PHASE 5 CONSOLIDATED VERIFICATION SUMMARY")
    print("=" * 80)

    for result in results:
        status = "PASS" if result.passed else "FAIL"

        print(f"{status:<5} " f"{result.name:<52} " f"{result.elapsed_seconds:>8.2f}s")

    print("-" * 80)
    print(f"Configured verifiers: {len(VERIFIERS)}")
    print(f"Executed verifiers:   {len(results)}")
    print(f"Passed verifiers:     {passed}")
    print(f"Failed verifiers:     {failed}")
    print(f"Not executed:         {not_run}")
    print(f"Elapsed seconds:      {elapsed_seconds:.2f}")

    if failed == 0 and not_run == 0:
        print()
        print("PHASE 5 OFFLINE VERIFICATION PASSED")
        print("Historical acceptance remains a separate gate.")
        print("Deployment authorization is not established.")

    else:
        print()
        print("PHASE 5 OFFLINE VERIFICATION INCOMPLETE")

    print("=" * 80)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all Phase 5 offline verification scripts.")

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first unsuccessful verifier.",
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List configured verification scripts without executing them.",
    )

    arguments = parser.parse_args()

    if arguments.list:
        for index, name in enumerate(VERIFIERS, start=1):
            print(f"{index:02d}. {name}")

        return 0

    started = time.perf_counter()

    results: list[VerificationResult] = []

    print("=" * 80)
    print("F1-RSAI PHASE 5: TYRE DEGRADATION INTELLIGENCE")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Python executable: {sys.executable}")
    print(f"Verification scripts: {len(VERIFIERS)}")

    try:
        for name in VERIFIERS:
            result = run_verifier(name)

            results.append(result)

            if arguments.fail_fast and not result.passed:
                break

    except KeyboardInterrupt:
        print("\nVerification interrupted.")

        print_summary(
            tuple(results),
            time.perf_counter() - started,
        )

        return 130

    print_summary(
        tuple(results),
        time.perf_counter() - started,
    )

    if len(results) != len(VERIFIERS):
        return 1

    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
