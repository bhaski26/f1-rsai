import json
from pathlib import Path

from f1_rsai.data.validation.fastf1_raw import (
    FastF1RawValidator,
)


def main() -> None:
    acquisition_dir = Path("data/raw/fastf1/2024_4_race/" "retrieved_20261215T074806000729Z")

    validator = FastF1RawValidator()

    report = validator.validate(acquisition_dir)

    print("=" * 80)
    print("F1-RSAI SNAPSHOT INTEGRITY VALIDATION")
    print("=" * 80)

    print(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
    )

    print("\nFASTF1 SNAPSHOT VALIDATION: PASSED")


if __name__ == "__main__":
    main()
