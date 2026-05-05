"""
jwt/api_jwt.py
--------------
High-level JWT encode / decode API.

Design rationale
~~~~~~~~~~~~~~~~
``PyJWT`` is a thin orchestrator:

* Depends on ``JWSBackend`` (abstraction) not ``PyJWS`` directly — DIP.
* All claim validation delegated to ``ClaimsValidator`` — SRP.
* Deprecation warnings centralised in ``warn_deprecated_kwargs`` — DRY.
* ``PyJWS`` injected via constructor — no protected-member patching.
* ``_validate_iss`` kept as a thin wrapper on ``PyJWT`` for backwards
  compatibility with the existing test suite, delegates to the public
  ``ClaimsValidator.validate_iss`` — eliminating W0212.
"""

from __future__ import annotations

import json
import os
import warnings
from calendar import timegm
from collections.abc import Container, Iterable, Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Union, cast

from .api_jws import PyJWS, _ALGORITHM_UNSET, _jws_global_obj
from .claims_validator import ClaimsValidator
from .exceptions import DecodeError
from .interfaces import JWSBackend
from .warnings import warn_deprecated_kwargs

if TYPE_CHECKING or bool(os.getenv("SPHINX_BUILD", "")):
    import sys

    if sys.version_info >= (3, 10):
        from typing import TypeAlias
    else:
        from typing_extensions import TypeAlias

    from .algorithms import AllowedPrivateKeys, AllowedPublicKeys
    from .api_jwk import PyJWK
    from .types import FullOptions, Options, SigOptions

    AllowedPrivateKeyTypes: TypeAlias = Union[AllowedPrivateKeys, PyJWK, str, bytes]
    AllowedPublicKeyTypes: TypeAlias = Union[AllowedPublicKeys, PyJWK, str, bytes]


class PyJWT:
    """
    Encodes and decodes JSON Web Tokens.

    :param options: Optional dict overriding default verification flags.
    :param jws_backend: Optional :class:`~jwt.interfaces.JWSBackend`
        implementation. Defaults to :class:`~jwt.api_jws.PyJWS`.
        Pass a custom instance for testing or alternative backends.
    """

    def __init__(
        self,
        options: Options | None = None,
        jws_backend: JWSBackend | None = None,
    ) -> None:
        self.options: FullOptions = self._get_default_options()
        if options is not None:
            self.options = self._merge_options(options)

        # DIP: depend on JWSBackend abstraction, not PyJWS directly.
        self._jws: JWSBackend = jws_backend or PyJWS(
            options=self._get_sig_options()
        )

    # ------------------------------------------------------------------
    # Options helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_default_options() -> FullOptions:
        return {
            "verify_signature": True,
            "verify_exp": True,
            "verify_nbf": True,
            "verify_iat": True,
            "verify_aud": True,
            "verify_iss": True,
            "verify_sub": True,
            "verify_jti": True,
            "require": [],
            "strict_aud": False,
            "enforce_minimum_key_length": False,
        }

    def _get_sig_options(self) -> SigOptions:
        return {
            "verify_signature": self.options["verify_signature"],
            "enforce_minimum_key_length": self.options.get(
                "enforce_minimum_key_length", False
            ),
        }

    def _merge_options(self, options: Options | None = None) -> FullOptions:
        if options is None:
            return self.options

        if not options.get("verify_signature", True):
            options["verify_exp"] = options.get("verify_exp", False)
            options["verify_nbf"] = options.get("verify_nbf", False)
            options["verify_iat"] = options.get("verify_iat", False)
            options["verify_aud"] = options.get("verify_aud", False)
            options["verify_iss"] = options.get("verify_iss", False)
            options["verify_sub"] = options.get("verify_sub", False)
            options["verify_jti"] = options.get("verify_jti", False)
        return {**self.options, **options}

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

    def encode(
        self,
        payload: dict[str, Any],
        key: AllowedPrivateKeyTypes,
        algorithm: str | None = _ALGORITHM_UNSET,  # type: ignore[assignment]
        headers: dict[str, Any] | None = None,
        json_encoder: type[json.JSONEncoder] | None = None,
        sort_headers: bool = True,
    ) -> str:
        """Encode *payload* as a signed JSON Web Token string."""
        if not isinstance(payload, dict):
            raise TypeError(
                "Expecting a dict object, as JWT only supports "
                "JSON objects as payloads."
            )

        payload = payload.copy()
        for time_claim in ["exp", "iat", "nbf"]:
            if isinstance(payload.get(time_claim), datetime):
                payload[time_claim] = timegm(payload[time_claim].utctimetuple())

        if "iss" in payload and not isinstance(payload["iss"], str):
            raise TypeError("Issuer (iss) must be a string.")

        json_payload = self._encode_payload(
            payload,
            headers=headers,
            json_encoder=json_encoder,
        )

        return self._jws.encode(
            json_payload,
            key,
            algorithm,
            headers,
            json_encoder,
            sort_headers=sort_headers,
        )

    def _encode_payload(
        self,
        payload: dict[str, Any],
        headers: dict[str, Any] | None = None,
        json_encoder: type[json.JSONEncoder] | None = None,
    ) -> bytes:
        """
        Serialise *payload* to bytes ready for signing.

        Subclasses may override to compress or otherwise transform the
        payload before it reaches the JWS layer.
        """
        return json.dumps(
            payload,
            separators=(",", ":"),
            cls=json_encoder,
        ).encode("utf-8")

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def decode_complete(
        self,
        jwt: str | bytes,
        key: AllowedPublicKeyTypes = "",
        algorithms: Sequence[str] | None = None,
        options: Options | None = None,
        verify: bool | None = None,
        detached_payload: bytes | None = None,
        audience: str | Iterable[str] | None = None,
        issuer: str | Container[str] | None = None,
        subject: str | None = None,
        leeway: float | timedelta = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Identical to :meth:`decode` but returns a dict with keys
        ``"header"``, ``"payload"``, and ``"signature"``.
        """
        # DRY: shared helper replaces the duplicated warn block
        warn_deprecated_kwargs("decode_complete", kwargs)

        if options is None:
            verify_signature = True
        else:
            verify_signature = options.get("verify_signature", True)

        if verify is not None and verify != verify_signature:
            warnings.warn(
                "The `verify` argument to `decode` does nothing in PyJWT 2.0 and newer. "
                "The equivalent is setting `verify_signature` to False in the `options` "
                "dictionary. This invocation has a mismatch between the kwarg and the "
                "option entry.",
                category=DeprecationWarning,
                stacklevel=2,
            )

        merged_options = self._merge_options(options)

        sig_options: SigOptions = {"verify_signature": verify_signature}
        decoded = self._jws.decode_complete(
            jwt,
            key=key,
            algorithms=algorithms,
            options=sig_options,
            detached_payload=detached_payload,
        )

        payload = self._decode_payload(decoded)

        # SRP: delegate all claim validation to ClaimsValidator
        ClaimsValidator(
            options=merged_options,
            audience=audience,
            issuer=issuer,
            subject=subject,
            leeway=leeway,
        ).validate(payload)

        decoded["payload"] = payload
        return decoded

    def _decode_payload(self, decoded: dict[str, Any]) -> dict[str, Any]:
        """
        Deserialise the JWS payload bytes to a Python dict.

        Subclasses may override to handle compressed or custom encodings.
        """
        try:
            payload: dict[str, Any] = json.loads(decoded["payload"])
        except ValueError as e:
            raise DecodeError(f"Invalid payload string: {e}") from e
        if not isinstance(payload, dict):
            raise DecodeError("Invalid payload string: must be a json object")
        return payload

    def decode(
        self,
        jwt: str | bytes,
        key: AllowedPublicKeys | PyJWK | str | bytes = "",
        algorithms: Sequence[str] | None = None,
        options: Options | None = None,
        verify: bool | None = None,
        detached_payload: bytes | None = None,
        audience: str | Iterable[str] | None = None,
        subject: str | None = None,
        issuer: str | Container[str] | None = None,
        leeway: float | timedelta = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Verify the ``jwt`` token signature and return the payload claims."""
        # DRY: shared helper replaces the duplicated warn block
        warn_deprecated_kwargs("decode", kwargs)

        decoded = self.decode_complete(
            jwt,
            key,
            algorithms,
            options,
            verify=verify,
            detached_payload=detached_payload,
            audience=audience,
            subject=subject,
            issuer=issuer,
            leeway=leeway,
        )
        return cast(dict[str, Any], decoded["payload"])

    # ------------------------------------------------------------------
    # Backwards-compatibility wrappers
    # ------------------------------------------------------------------

    def _validate_iss(
        self,
        payload: dict[str, Any],
        issuer: str | Container[str] | None = None,
    ) -> None:
        """
        Preserved for backwards compatibility — tests and subclasses call
        this directly.  Delegates to the public ``ClaimsValidator.validate_iss``
        to avoid W0212 protected-member access.
        """
        ClaimsValidator(
            options=self.options,
            issuer=issuer,
        ).validate_iss(payload)


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------
# PyJWS injected explicitly — no protected-member patching.
_jwt_global_obj = PyJWT(jws_backend=_jws_global_obj)
encode = _jwt_global_obj.encode
decode_complete = _jwt_global_obj.decode_complete
decode = _jwt_global_obj.decode
