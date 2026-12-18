from __future__ import annotations

import os
from collections.abc import Mapping

ALLOWED_ENVIRONMENT_VARIABLES = frozenset(
    {
        # Windows runtime and system directories.
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "PATHEXT",
        "OS",
        # Temporary storage.
        "TEMP",
        "TMP",
        "TMPDIR",
        # User directory resolution.
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_CONFIG_HOME",
        # Locale and timezone.
        "LANG",
        "LANGUAGE",
        "LC_ALL",
        "LC_CTYPE",
        "LC_NUMERIC",
        "LC_TIME",
        "TZ",
        # Runtime resource configuration.
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_ARCHITEW6432",
    }
)


def build_worker_environment(
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a restricted environment for offline workers.

    Authentication credentials, proxy configuration, Python
    import overrides and unrelated application secrets are
    excluded by default.
    """

    inherited = os.environ if source is None else source

    environment: dict[str, str] = {}

    for name, value in inherited.items():
        normalized = name.upper()

        if normalized not in ALLOWED_ENVIRONMENT_VARIABLES:
            continue

        environment[normalized] = value

    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"

    return environment
