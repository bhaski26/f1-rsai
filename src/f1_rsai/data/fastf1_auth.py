from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import fastf1

from f1_rsai.data.fastf1_config import (
    AuthenticationMethod,
    FastF1AcquisitionConfig,
)
from f1_rsai.data.fastf1_lifecycle import (
    LifecycleFailureKind,
    protected_cleanup,
)

AUTH_METHOD_ENVIRONMENT_VARIABLE = "FASTF1_AUTH_METHOD"

AUTHENTICATION_RESET_FAILURE_NOTE = (
    "FastF1 authentication reset also failed. " "Provider authentication state may be uncertain."
)


class FastF1AuthenticationError(RuntimeError):
    """Raised when authentication configuration fails."""


class FastF1AuthenticationManager:
    """Configure provider authentication without storing credentials.

    Authentication configuration is process-global in FastF1.

    Callers must serialize provider configuration and acquisition.
    """

    @staticmethod
    def resolve_method(
        method: AuthenticationMethod,
    ) -> AuthenticationMethod:
        """Resolve explicit or environment-based authentication."""

        if not isinstance(method, AuthenticationMethod):
            raise FastF1AuthenticationError("Invalid authentication method.")

        if method != AuthenticationMethod.DEFAULT:
            return method

        environment_value = os.environ.get(AUTH_METHOD_ENVIRONMENT_VARIABLE)

        if environment_value is None:
            return AuthenticationMethod.DEFAULT

        normalized = environment_value.strip().lower()

        if normalized == AuthenticationMethod.PASSWORD.value:
            return AuthenticationMethod.PASSWORD

        if normalized == AuthenticationMethod.BROWSER.value:
            return AuthenticationMethod.BROWSER

        raise FastF1AuthenticationError("Invalid FASTF1_AUTH_METHOD configuration.")

    def configure(
        self,
        config: FastF1AcquisitionConfig,
    ) -> AuthenticationMethod:
        """Apply authentication selection for online acquisition."""

        if not config.permits_authentication:
            return AuthenticationMethod.DEFAULT

        method = self.resolve_method(config.authentication_method)

        provider_method = None if method == AuthenticationMethod.DEFAULT else method.value

        try:
            fastf1.set_auth_method(provider_method)

        except Exception as exc:
            raise FastF1AuthenticationError("Unable to configure FastF1 authentication.") from exc

        return method

    @staticmethod
    def reset() -> None:
        """Reset explicit provider authentication selection."""

        try:
            fastf1.set_auth_method(None)

        except Exception as exc:
            raise FastF1AuthenticationError("Unable to reset FastF1 authentication.") from exc

    @contextmanager
    def authentication_context(
        self,
        config: FastF1AcquisitionConfig,
    ) -> Iterator[AuthenticationMethod]:
        """Manage authentication for one serialized acquisition."""

        if not config.permits_authentication:
            yield AuthenticationMethod.DEFAULT
            return

        with protected_cleanup(
            self.reset,
            kind=LifecycleFailureKind.AUTHENTICATION_RESET,
            note=AUTHENTICATION_RESET_FAILURE_NOTE,
        ):
            method = self.configure(config)

            yield method
