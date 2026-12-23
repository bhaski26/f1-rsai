"""Execute the complete Phase 6 standalone verification suite."""

import subprocess
import sys
from pathlib import Path

VERIFIERS = (
    "verify_pit_strategy_foundation.py",
    "verify_pit_loss_model.py",
    "verify_pit_strategy_constraints.py",
    "verify_pit_race_time.py",
    "verify_pit_strategy_optimizer.py",
    "verify_pit_stop_timing.py",
    "verify_pit_timing_integration.py",
    "verify_pit_compound_integration.py",
    "verify_pit_uncertainty.py",
    "verify_pit_uncertainty_integration.py",
    "verify_pit_risk_optimizer.py",
    "verify_pit_robustness.py",
    "verify_pit_joint_uncertainty.py",
    "verify_pit_dynamic_strategy.py",
)


def main() -> None:
    root = Path(__file__).resolve().parent

    print("=" * 76, flush=True)
    print(
        "F1-RSAI | PHASE 6 | FINAL ACCEPTANCE",
        flush=True,
    )
    print("=" * 76, flush=True)

    for name in VERIFIERS:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Required verifier missing: {name}")

    passed = []
    failed = []

    for name in VERIFIERS:
        print(
            f"\nExecuting: {name}",
            flush=True,
        )

        result = subprocess.run(
            [
                sys.executable,
                "-u",
                str(root / name),
            ],
            check=False,
        )

        if result.returncode == 0:
            passed.append(name)
        else:
            failed.append(name)

    print("\n" + "=" * 76)
    print("PHASE 6 VERIFICATION SUMMARY")
    print("=" * 76)

    for name in passed:
        print(f"[PASS] {name}")

    for name in failed:
        print(f"[FAIL] {name}")

    print("-" * 76)
    print(f"Standalone verifiers: " f"{len(passed)}/{len(VERIFIERS)} passed")

    print("Historical validation: NOT ESTABLISHED")
    print("Live race validation: NOT ESTABLISHED")
    print("Deployment authorized: NO")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
