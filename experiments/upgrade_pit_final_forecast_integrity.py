"""Complete compound-offset support and joint forecast horizon validation."""

import ast
from pathlib import Path

ROOT = Path("src/f1_rsai/modeling")


def replace_once(
    source: str,
    old: str,
    new: str,
) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source structure: {old!r}")

    return source.replace(old, new, 1)


def has_import(
    source: str,
    name: str,
) -> bool:
    tree = ast.parse(source)

    return any(
        isinstance(node, ast.ImportFrom)
        and any((alias.asname or alias.name) == name for alias in node.names)
        for node in tree.body
    )


def ensure_import(
    source: str,
    module: str,
    name: str,
) -> str:
    if has_import(source, name):
        return source

    tree = ast.parse(source)

    imports = [
        node
        for node in tree.body
        if isinstance(
            node,
            (ast.Import, ast.ImportFrom),
        )
    ]

    if not imports:
        raise RuntimeError("Cannot determine import insertion boundary.")

    insertion = imports[-1].end_lineno

    if insertion is None:
        raise RuntimeError("Import insertion boundary unavailable.")

    lines = source.splitlines(keepends=True)

    lines.insert(
        insertion,
        f"\nfrom {module} import {name}\n",
    )

    return "".join(lines)


def find_offset_module() -> str:
    path = ROOT / "pit_lap_pace.py"

    tree = ast.parse(path.read_text(encoding="utf-8"))

    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and any(alias.name == "TyreCompoundOffsetResult" for alias in node.names)
    ]

    if len(matches) != 1:
        raise RuntimeError("Cannot identify compound-offset module.")

    node = matches[0]

    if node.module is None or node.level != 0:
        raise RuntimeError("Unexpected compound-offset import structure.")

    return node.module


def upgrade_factory(source: str) -> str:
    source = ensure_import(
        source,
        find_offset_module(),
        "TyreCompoundOffsetResult",
    )

    field = "offsets: TyreCompoundOffsetResult | None = None"

    if field not in source:
        source = replace_once(
            source,
            "early_age_policy: PitEarlyAgePolicy | None = None",
            (
                "early_age_policy: PitEarlyAgePolicy | None = None\n"
                "    offsets: TyreCompoundOffsetResult | None = None"
            ),
        )

    if "offsets=self.offsets," not in source:
        source = replace_once(
            source,
            "configuration=self.pace_configuration,",
            """offsets=self.offsets,
            configuration=self.pace_configuration,""",
        )

    if '"offsets":' not in source:
        source = replace_once(
            source,
            '"context": context.fingerprint(),',
            """"context": context.fingerprint(),
                "offsets": (
                    self.offsets.fingerprint()
                    if self.offsets is not None
                    else None
                ),""",
        )

    return source


def find_forecast_method(
    source: str,
) -> ast.FunctionDef:
    tree = ast.parse(source)

    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PitJointEnvironment"
    ]

    if len(classes) != 1:
        raise RuntimeError("Cannot identify joint environment class.")

    methods = [
        node
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef) and node.name == "forecast"
    ]

    if len(methods) != 1:
        raise RuntimeError("Cannot identify joint forecast method.")

    return methods[0]


def upgrade_joint(source: str) -> str:
    source = ensure_import(
        source,
        "f1_rsai.modeling.pit_uncertainty_contract",
        "PitUncertaintyError",
    )

    marker = "Joint baseline does not cover the remaining race."

    if marker in source:
        return source

    method = find_forecast_method(source)

    candidates = [
        node
        for node in method.body
        if isinstance(node, ast.If) and "baseline.strategy_fingerprint" in ast.unparse(node.test)
    ]

    if len(candidates) != 1:
        raise RuntimeError("Cannot identify baseline identity validation.")

    insertion = candidates[0].end_lineno

    if insertion is None:
        raise RuntimeError("Cannot determine insertion boundary.")

    validation = """
        expected_laps = tuple(
            range(
                plan.race_state.completed_laps + 1,
                plan.race_state.scheduled_laps + 1,
            )
        )

        actual_laps = tuple(
            lap.race_lap for lap in baseline.laps
        )

        if actual_laps != expected_laps:
            raise PitUncertaintyError(
                "Joint baseline does not cover the remaining race."
            )

"""

    lines = source.splitlines(keepends=True)

    lines.insert(insertion, validation)

    return "".join(lines)


def main() -> None:
    factory_path = ROOT / "pit_dynamic_forecast_factory.py"

    joint_path = ROOT / "pit_joint_uncertainty.py"

    originals = {
        factory_path: factory_path.read_text(encoding="utf-8"),
        joint_path: joint_path.read_text(encoding="utf-8"),
    }

    updates = {
        factory_path: upgrade_factory(originals[factory_path]),
        joint_path: upgrade_joint(originals[joint_path]),
    }

    for path, source in updates.items():
        compile(source, str(path), "exec")

    for path, source in updates.items():
        if source == originals[path]:
            print(f"Already updated: {path}")
            continue

        path.write_text(
            source,
            encoding="utf-8",
        )

        print(f"Updated: {path}")

    print("Final forecast integrity safeguards installed.")


if __name__ == "__main__":
    main()
