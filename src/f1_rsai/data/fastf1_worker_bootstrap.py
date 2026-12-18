from __future__ import annotations

import importlib
import platform


def initialize_worker_dependencies() -> None:
    """Initialize trusted dependency metadata before isolation.

    Python platform detection may launch a local subprocess
    on Windows.

    urllib3 performs a local IPv6 capability probe during
    its initial import.

    These initialization operations must complete before
    activating the acquisition network guard.

    FastF1 acquisition and provider initialization remain
    subject to the network isolation policy.
    """

    platform.uname()

    importlib.import_module("urllib3")
