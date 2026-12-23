"""Integrate explicit early-age assumptions into pit strategy forecasts."""

import re
from pathlib import Path

ROOT = Path("src/f1_rsai/modeling")

FILES = (
    "pit_compound_normalization.py",
    "pit_offset_reference.py",
    "pit_lap_pace.py",
)

pending: dict[Path, str] = {}

BRIDGE_IMPORT = """from f1_rsai.modeling.pit_early_age_bridge import (
    PitDegradationPrediction,
    PitEarlyAgeBridge,
    PitEarlyAgePolicy,
)
"""


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected source structure: {old!r}")

    return source.replace(old, new, 1)


def add_import(source: str) -> str:
    marker = "from f1_rsai.modeling.tyre_hierarchy_inference import ("

    return replace_once(
        source,
        marker,
        BRIDGE_IMPORT + marker,
    )


def add_policy_parameter(source: str, class_name: str) -> str:
    class_start = source.index(f"class {class_name}:")
    init_start = source.index("    def __init__(", class_start)
    signature_end = source.index("    ) -> None:", init_start)

    signature = source[init_start:signature_end]

    if "early_age_policy" in signature:
        raise RuntimeError(f"Policy already present in {class_name}")

    if "*" not in signature:
        signature += "        *,\n"

    signature += "        early_age_policy: PitEarlyAgePolicy | None = None,\n"

    return source[:init_start] + signature + source[signature_end:]


def add_bridge(source: str) -> str:
    return replace_once(
        source,
        "        self.inference = inference",
        """        self.inference = inference
        self.early_age_policy = early_age_policy
        self.early_age_bridge = (
            None
            if early_age_policy is None
            else PitEarlyAgeBridge(inference, early_age_policy)
        )""",
    )


def replace_predictions(source: str) -> str:
    old = "self.inference.predict("

    if old not in source:
        raise RuntimeError("No hierarchy prediction calls found.")

    return source.replace(
        old,
        "self._predict_degradation(",
    )


def add_prediction_method(
    source: str,
    class_name: str,
) -> str:
    class_start = source.index(f"class {class_name}:")
    method_start = source.index("    def __init__(", class_start)

    method = """    def _predict_degradation(
        self,
        request: TyreHierarchyInferenceRequest,
    ) -> PitDegradationPrediction:
        if self.early_age_bridge is not None:
            return self.early_age_bridge.predict(request)

        return self.inference.predict(request)

"""

    return source[:method_start] + method + source[method_start:]


def widen_prediction_types(source: str) -> str:
    return re.sub(
        r"(?<=: )TyreHierarchyInferenceResult\b" r"|(?<=-> )TyreHierarchyInferenceResult\b",
        "PitDegradationPrediction",
        source,
    )


def forward_policy(
    source: str,
    constructor: str,
) -> str:
    pattern = (
        rf"({constructor}\(\s*inference\s*," rf"\s*(?:offsets\s*=\s*)?offsets)" rf"(\s*,?\s*\))"
    )

    source, count = re.subn(
        pattern,
        r"\1, early_age_policy=early_age_policy)",
        source,
    )

    if count != 1:
        raise RuntimeError(f"Could not locate unique {constructor} construction.")

    return source


classes = {
    "pit_compound_normalization.py": "PitCompoundNormalizer",
    "pit_offset_reference.py": "PitOffsetReferenceTranslator",
    "pit_lap_pace.py": "PitLapPaceEngine",
}

for filename in FILES:
    path = ROOT / filename
    source = path.read_text(encoding="utf-8")

    source = add_import(source)
    source = add_policy_parameter(source, classes[filename])
    source = add_bridge(source)
    source = replace_predictions(source)
    source = add_prediction_method(source, classes[filename])
    source = widen_prediction_types(source)

    if filename == "pit_lap_pace.py":
        source = forward_policy(
            source,
            "PitCompoundNormalizer",
        )

        source = forward_policy(
            source,
            "PitOffsetReferenceTranslator",
        )

    pending[path] = source

# Validate every modified module before writing any changes.
for path, source in pending.items():
    compile(source, str(path), "exec")

for path, source in pending.items():
    path.write_text(source, encoding="utf-8")
    print(f"Updated: {path}")

print("Early-age forecasting integration completed.")
