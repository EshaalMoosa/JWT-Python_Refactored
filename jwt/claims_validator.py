"""
jwt/claims_validator.py
-----------------------
Single-responsibility class for validating JWT payload claims.

Design rationale
~~~~~~~~~~~~~~~~
Previously all claim-validation logic lived inside ``PyJWT._validate_claims``
and its helpers.  That meant ``api_jwt`` had direct imports of every exception
type and mixed policy (which claims to check) with mechanism (how to check
them).

Moving validation into ``ClaimsValidator`` gives us:

* **SRP** — ``PyJWT`` is responsible for encode/decode orchestration;
  ``ClaimsValidator`` is responsible for claim correctness.
* **Testability** — validators can be unit-tested without constructing a full
  ``PyJWT`` instance or touching cryptography.
* **Reduced coupling** — ``api_jwt`` no longer needs to import every
  individual exception; it only imports ``ClaimsValidator``.
* **OCP** — new claim types can be added by extending ``ClaimsValidator``
  without touching ``PyJWT``.
"""

from __future__ import annotations

from collections.abc import Container, Iterable
from datetime import datetime, timedelta, timezone
from typing import Any

from .exceptions import (
    DecodeError,
    ExpiredSignatureError,
    ImmatureSignatureError,
    InvalidAudienceError,
    InvalidIssuedAtError,
    InvalidIssuerError,
    InvalidJTIError,
    InvalidSubjectError,
    MissingRequiredClaimError,
)
from .types import FullOptions


# pylint: disable=too-few-public-methods
class ClaimsValidator:
    """
    Validates the standard JWT registered claims in a decoded payload.

    Instantiate once per decode call with the relevant options and
    expected values, then call :meth:`validate`.

    :param options: Merged ``FullOptions`` dict controlling which claims
                    are verified.
    :param audience: Expected ``aud`` value(s), or ``None`` to skip.
    :param issuer: Expected ``iss`` value(s), or ``None`` to skip.
    :param subject: Expected ``sub`` value, or ``None`` to skip.
    :param leeway: Clock-skew tolerance in seconds (or as a
                   :class:`~datetime.timedelta`).
    """

    def __init__(
        self,
        options: FullOptions,
        audience: str | Iterable[str] | None = None,
        issuer: str | Container[str] | None = None,
        subject: str | None = None,
        leeway: float | timedelta = 0,
    ) -> None:
        self._options = options
        self._audience = audience
        self._issuer = issuer
        self._subject = subject
        self._leeway = self._normalize_leeway(leeway)

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def validate(self, payload: dict[str, Any]) -> None:
        """
        Run all enabled claim checks against *payload*.

        :param payload: Decoded JWT payload dict.
        :raises MissingRequiredClaimError: if a required claim is absent.
        :raises InvalidIssuedAtError: if ``iat`` is not an integer.
        :raises ImmatureSignatureError: if ``nbf`` or ``iat`` is in the future.
        :raises ExpiredSignatureError: if ``exp`` is in the past.
        :raises InvalidIssuerError: if ``iss`` does not match.
        :raises InvalidAudienceError: if ``aud`` does not match.
        :raises InvalidSubjectError: if ``sub`` does not match.
        :raises InvalidJTIError: if ``jti`` is not a string.
        """
        self._check_audience_type()
        self._validate_required_claims(payload)

        now = self._now()
        self._validate_time_claims(payload, now)
        self._validate_identity_claims(payload)

    def validate_iss(self, payload: dict[str, Any]) -> None:
        """
        Public entry point for issuer-only validation.

        Exposed so that ``PyJWT._validate_iss`` can delegate here without
        accessing a protected member, eliminating the ``W0212`` pylint
        warning while keeping the logic in one place.

        :param payload: Decoded JWT payload dict.
        :raises MissingRequiredClaimError: if ``iss`` is absent.
        :raises InvalidIssuerError: if ``iss`` does not match the expected issuer.
        """
        self._validate_iss(payload)

    # ------------------------------------------------------------------
    # Private helpers — time claims
    # ------------------------------------------------------------------

    def _validate_time_claims(
        self, payload: dict[str, Any], now: float
    ) -> None:
        """Validate iat, nbf, and exp in order."""
        if "iat" in payload and self._options["verify_iat"]:
            self._validate_iat(payload, now)

        if "nbf" in payload and self._options["verify_nbf"]:
            self._validate_nbf(payload, now)

        if "exp" in payload and self._options["verify_exp"]:
            self._validate_exp(payload, now)

    def _validate_iat(self, payload: dict[str, Any], now: float) -> None:
        """Issued-at must be an integer and must not be in the future."""
        try:
            iat = int(payload["iat"])
        except ValueError:
            raise InvalidIssuedAtError(
                "Issued At claim (iat) must be an integer."
            ) from None
        if iat > (now + self._leeway):
            raise ImmatureSignatureError("The token is not yet valid (iat)")

    def _validate_nbf(self, payload: dict[str, Any], now: float) -> None:
        """Not-before must be an integer and must not be in the future."""
        try:
            nbf = int(payload["nbf"])
        except ValueError:
            raise DecodeError(
                "Not Before claim (nbf) must be an integer."
            ) from None
        if nbf > (now + self._leeway):
            raise ImmatureSignatureError("The token is not yet valid (nbf)")

    def _validate_exp(self, payload: dict[str, Any], now: float) -> None:
        """Expiration must be an integer and must not be in the past."""
        try:
            exp = int(payload["exp"])
        except ValueError:
            raise DecodeError(
                "Expiration Time claim (exp) must be an integer."
            ) from None
        if exp <= (now - self._leeway):
            raise ExpiredSignatureError("Signature has expired")

    # ------------------------------------------------------------------
    # Private helpers — identity claims
    # ------------------------------------------------------------------

    def _validate_identity_claims(self, payload: dict[str, Any]) -> None:
        """Validate iss, aud, sub, and jti."""
        if self._options["verify_iss"]:
            self._validate_iss(payload)

        if self._options["verify_aud"]:
            self._validate_aud(payload)

        if self._options["verify_sub"]:
            self._validate_sub(payload)

        if self._options["verify_jti"]:
            self._validate_jti(payload)

    def _validate_iss(self, payload: dict[str, Any]) -> None:
        """Issuer claim validation."""
        if self._issuer is None:
            return

        if "iss" not in payload:
            raise MissingRequiredClaimError("iss")

        iss = payload["iss"]
        if not isinstance(iss, str):
            raise InvalidIssuerError("Payload Issuer (iss) must be a string")

        if isinstance(self._issuer, str):
            if iss != self._issuer:
                raise InvalidIssuerError("Invalid issuer")
        else:
            try:
                if iss not in self._issuer:
                    raise InvalidIssuerError("Invalid issuer")
            except TypeError:
                raise InvalidIssuerError(
                    'Issuer param must be "str" or "Container[str]"'
                ) from None

    def _validate_aud(self, payload: dict[str, Any]) -> None:
        """Audience claim validation (strict or relaxed)."""
        if self._audience is None:
            if "aud" in payload and payload["aud"]:
                raise InvalidAudienceError("Invalid audience")
            return

        if "aud" not in payload or not payload["aud"]:
            raise MissingRequiredClaimError("aud")

        audience_claims = payload["aud"]

        if self._options.get("strict_aud", False):
            self._validate_aud_strict(audience_claims)
        else:
            self._validate_aud_relaxed(audience_claims)

    def _validate_aud_strict(self, audience_claims: Any) -> None:
        """Exact single-string audience match."""
        if not isinstance(self._audience, str):
            raise InvalidAudienceError("Invalid audience (strict)")
        if not isinstance(audience_claims, str):
            raise InvalidAudienceError("Invalid claim format in token (strict)")
        if self._audience != audience_claims:
            raise InvalidAudienceError("Audience doesn't match (strict)")

    def _validate_aud_relaxed(self, audience_claims: Any) -> None:
        """List-membership audience match."""
        if isinstance(audience_claims, str):
            audience_claims = [audience_claims]
        if not isinstance(audience_claims, list):
            raise InvalidAudienceError("Invalid claim format in token")
        if any(not isinstance(c, str) for c in audience_claims):
            raise InvalidAudienceError("Invalid claim format in token")

        audience = (
            [self._audience]
            if isinstance(self._audience, str)
            else list(self._audience)
        )
        if all(aud not in audience_claims for aud in audience):
            raise InvalidAudienceError("Audience doesn't match")

    def _validate_sub(self, payload: dict[str, Any]) -> None:
        """Subject claim validation — optional claim."""
        if "sub" not in payload:
            return
        if not isinstance(payload["sub"], str):
            raise InvalidSubjectError("Subject must be a string")
        if self._subject is not None and payload["sub"] != self._subject:
            raise InvalidSubjectError("Invalid subject")

    def _validate_jti(self, payload: dict[str, Any]) -> None:
        """JWT ID validation — optional claim."""
        if "jti" not in payload:
            return
        if not isinstance(payload.get("jti"), str):
            raise InvalidJTIError("JWT ID must be a string")

    # ------------------------------------------------------------------
    # Private helpers — required claims and utilities
    # ------------------------------------------------------------------

    def _validate_required_claims(self, payload: dict[str, Any]) -> None:
        """Raise if any explicitly required claim is missing."""
        for claim in self._options.get("require", []):
            if payload.get(claim) is None:
                raise MissingRequiredClaimError(claim)

    def _check_audience_type(self) -> None:
        """Guard against an audience value of an unsupported type."""
        if self._audience is not None and not isinstance(
            self._audience, (str, Iterable)
        ):
            raise TypeError("audience must be a string, iterable or None")

    @staticmethod
    def _normalize_leeway(leeway: float | timedelta) -> float:
        """Convert timedelta leeway to seconds."""
        if isinstance(leeway, timedelta):
            return leeway.total_seconds()
        return leeway

    @staticmethod
    def _now() -> float:
        """Current UTC timestamp."""
        return datetime.now(tz=timezone.utc).timestamp()
