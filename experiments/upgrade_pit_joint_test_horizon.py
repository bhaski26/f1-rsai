"""Align legacy synthetic joint forecasts with the complete race horizon."""

import ast
from pathlib import Path

PATH = Path("tests/modeling/test_pit_joint_uncertainty.py")


def main() -> None:
    source = PATH.read_text(encoding="utf-8")

    marker = "_complete_synthetic_joint_horizon"

    if marker in source:
        print("Joint test horizon correction already installed.")
        return

    tree = ast.parse(source)

    required_tests = {
        "test_joint_expected_time",
        "test_joint_forecast_values",
    }

    tests = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in required_tests
    ]

    if {node.name for node in tests} != required_tests:
        raise RuntimeError("Cannot identify the legacy joint uncertainty tests.")

    helper = '''

def _complete_synthetic_joint_horizon(environment, plan):
    """Expand a synthetic aggregate into a complete lap-level baseline."""

    from dataclasses import replace

    parent = environment.parent
    original = parent.baseline(plan)

    expected_laps = tuple(
        range(
            plan.race_state.completed_laps + 1,
            plan.race_state.scheduled_laps + 1,
        )
    )

    if tuple(lap.race_lap for lap in original.laps) == expected_laps:
        return environment

    if len(original.laps) != 1 or not expected_laps:
        raise AssertionError(
            "Expected a legacy single-lap synthetic aggregate."
        )

    aggregate = original.laps[0]
    count = len(expected_laps)

    def provider(candidate):
        if candidate.fingerprint() != plan.fingerprint():
            raise AssertionError("Synthetic strategy identity mismatch.")

        laps = tuple(
            replace(
                aggregate,
                race_lap=race_lap,
                driving_time_seconds=aggregate.driving_time_seconds / count,
                degradation_change_seconds=(
                    aggregate.degradation_change_seconds / count
                ),
                compound_change_seconds=(
                    aggregate.compound_change_seconds / count
                ),
                fuel_change_seconds=aggregate.fuel_change_seconds / count,
                track_change_seconds=aggregate.track_change_seconds / count,
                pit_loss_seconds=aggregate.pit_loss_seconds / count,
                lower_pit_loss_seconds=(
                    aggregate.lower_pit_loss_seconds / count
                ),
                upper_pit_loss_seconds=(
                    aggregate.upper_pit_loss_seconds / count
                ),
                traffic_loss_seconds=aggregate.traffic_loss_seconds / count,
            )
            for race_lap in expected_laps
        )

        return replace(original, laps=laps)

    factors = environment.scenario.factors

    scenario = replace(
        environment.scenario,
        factors=replace(
            factors,
            additional_lap_seconds=factors.additional_lap_seconds / count,
        ),
    )

    scenario_set = replace(
        parent.scenario_set,
        scenarios=tuple(
            scenario
            if item.scenario_id == scenario.scenario_id
            else item
            for item in parent.scenario_set.scenarios
        ),
    )

    corrected_parent = replace(
        parent,
        baseline=provider,
        scenario_set=scenario_set,
    )

    return replace(
        environment,
        parent=corrected_parent,
        scenario=scenario,
    )
'''

    lines = source.splitlines(keepends=True)

    for test in sorted(
        tests,
        key=lambda node: node.lineno,
        reverse=True,
    ):
        start = test.lineno - 1
        end = test.end_lineno

        if end is None:
            raise RuntimeError("Cannot determine test source boundary.")

        section = "".join(lines[start:end])

        old = "item.forecast(plan)"

        if section.count(old) != 1:
            raise RuntimeError(f"Unexpected forecast expression in {test.name}.")

        section = section.replace(
            old,
            "_complete_synthetic_joint_horizon(item, plan).forecast(plan)",
            1,
        )

        lines[start:end] = section.splitlines(keepends=True)

    updated = "".join(lines) + helper

    compile(updated, str(PATH), "exec")

    PATH.write_text(
        updated,
        encoding="utf-8",
    )

    print(f"Updated: {PATH}")
    print("Legacy synthetic forecast horizons corrected.")
    print("Original aggregate numerical expectations preserved.")
    print("Production horizon validation unchanged.")


if __name__ == "__main__":
    main()
