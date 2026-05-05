"""
jwt/api_jws.py
--------------
JSON Web Signature (JWS) implementation.

Design rationale
~~~~~~~~~~~~~~~~
Header validation is now fully delegated to
:class:`~jwt.header_validator.HeaderValidatorRegistry`, satisfying the
Open-Closed Principle (D03): adding support for a new JWS header
parameter requires only registering a new
:class:`~jwt.header_validator.BaseHeaderValidator` subclass — ``PyJWS``
itself is never modified.
"""

from __future__ import annotations

import binascii
import json
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .algorithms import (
    Algorithm,
    get_default_algorithms,
    has_crypto,
    requires_cryptography,
)
from .api_jwk import PyJWK
from .exceptions import (
    DecodeError,
    InvalidAlgorithmError,
    InvalidKeyError,
    InvalidSignatureError,
    InvalidTokenError,
)
from .headervalidator import BaseHeaderValidator, HeaderValidatorRegistry
from .utils import base64url_decode, base64url_encode
from .warnings import InsecureKeyLengthWarning, warn_deprecated_kwargs

if TYPE_CHECKING:
    from .algorithms import AllowedPrivateKeys, AllowedPublicKeys
    from .types import SigOptions

_ALGORITHM_UNSET = object()


class PyJWS:
    """Low-level JSON Web Signature encoding and decoding."""

    header_typ = "JWT"

    def __init__(
        self,
        algorithms: Sequence[str] | None = None,
        options: SigOptions | None = None,
    ) -> None:
        self._algorithms = get_default_algorithms()
        self._valid_algs = (
            set(algorithms) if algorithms is not None else set(self._algorithms)
        )

        for key in list(self._algorithms.keys()):
            if key not in self._valid_algs:
                del self._algorithms[key]

        self.options: SigOptions = self._get_default_options()
        if options is not None:
            self.options = {**self.options, **options}

        # OCP (D03): header validation delegated to registry.
        # Register new header validators here without touching PyJWS logic.
        self._header_registry = HeaderValidatorRegistry()

    @staticmethod
    def _get_default_options() -> SigOptions:
        """Return the default JWS-level options."""
        return {"verify_signature": True, "enforce_minimum_key_length": False}

    def register_algorithm(self, alg_id: str, alg_obj: Algorithm) -> None:
        """
        Registers a new Algorithm for use when creating and verifying tokens.
        """
        if alg_id in self._algorithms:
            raise ValueError("Algorithm already has a handler.")

        if not isinstance(alg_obj, Algorithm):
            raise TypeError("Object is not of type `Algorithm`")

        self._algorithms[alg_id] = alg_obj
        self._valid_algs.add(alg_id)

    def unregister_algorithm(self, alg_id: str) -> None:
        """
        Unregisters an Algorithm for use when creating and verifying tokens.
        """
        if alg_id not in self._algorithms:
            raise KeyError(
                "The specified algorithm could not be removed"
                " because it is not registered."
            )

        del self._algorithms[alg_id]
        self._valid_algs.remove(alg_id)

    def get_algorithms(self) -> list[str]:
        """
        Returns a list of supported values for the `alg` parameter.
        """
        return list(self._valid_algs)

    def get_algorithm_by_name(self, alg_name: str) -> Algorithm:
        """
        For a given string name, return the matching Algorithm object.
        """
        try:
            return self._algorithms[alg_name]
        except KeyError as e:
            if not has_crypto and alg_name in requires_cryptography:
                raise NotImplementedError(
                    f"Algorithm '{alg_name}' could not be found. "
                    "Do you have cryptography installed?"
                ) from e
            raise NotImplementedError("Algorithm not supported") from e

    def register_header_validator(self, validator: BaseHeaderValidator) -> None:
        """
        Register a custom header validator with the header registry.

        This is the public OCP extension point for D03 — add support for
        a new JWS header parameter without modifying ``PyJWS``.

        :param validator: A :class:`~jwt.header_validator.BaseHeaderValidator`
            instance.
        """
        self._header_registry.register(validator)

    # -------------------------------------------------------------------------
    # Refactored: encode broken into focused helper methods
    # Original method had complexity C(17) — mixed responsibilities
    # -------------------------------------------------------------------------

    def encode(
        self,
        payload: bytes,
        key: AllowedPrivateKeys | PyJWK | str | bytes,
        algorithm: str | None = _ALGORITHM_UNSET,  # type: ignore[assignment]
        headers: dict[str, Any] | None = None,
        json_encoder: type[json.JSONEncoder] | None = None,
        is_payload_detached: bool = False,
        sort_headers: bool = True,
    ) -> str:
        """Sign *payload* and return a compact JWS token string."""
        algorithm_ = self._resolve_algorithm(key, algorithm)
        algorithm_, is_payload_detached = self._apply_header_overrides(
            headers, algorithm_, is_payload_detached
        )
        header = self._build_header(
            algorithm_, headers, is_payload_detached, json_encoder, sort_headers
        )
        segments = self._build_segments(payload, header, is_payload_detached)
        signing_input = b".".join(segments)
        key = self._prepare_key(key, algorithm_)
        signature = self._sign(signing_input, key, algorithm_)
        segments.append(base64url_encode(signature))

        if is_payload_detached:
            segments[1] = b""
        return b".".join(segments).decode("utf-8")

    def _resolve_algorithm(
        self,
        key: AllowedPrivateKeys | PyJWK | str | bytes,
        algorithm: str | None,
    ) -> str:
        """Resolve the algorithm to use based on key and algorithm parameter."""
        if algorithm is _ALGORITHM_UNSET:
            if isinstance(key, PyJWK):
                return key.algorithm_name
            return "HS256"
        if algorithm is None:
            if isinstance(key, PyJWK):
                return key.algorithm_name
            return "none"
        return algorithm

    def _apply_header_overrides(
        self,
        headers: dict[str, Any] | None,
        algorithm_: str,
        is_payload_detached: bool,
    ) -> tuple[str, bool]:
        """Apply any algorithm or b64 overrides from headers."""
        if not headers:
            return algorithm_, is_payload_detached

        headers_alg = headers.get("alg")
        if headers_alg:
            algorithm_ = headers_alg

        headers_b64 = headers.get("b64")
        if headers_b64 is False:
            is_payload_detached = True

        return algorithm_, is_payload_detached

    def _build_header(
        self,
        algorithm_: str,
        headers: dict[str, Any] | None,
        is_payload_detached: bool,
        json_encoder: type[json.JSONEncoder] | None,
        sort_headers: bool,
    ) -> bytes:
        """Build and encode the JWT header."""
        header: dict[str, Any] = {"typ": self.header_typ, "alg": algorithm_}

        if headers:
            self._validate_headers(headers, encoding=True)
            header.update(headers)

        if not header["typ"]:
            del header["typ"]

        if is_payload_detached:
            header["b64"] = False
        elif "b64" in header:
            del header["b64"]

        return json.dumps(
            header,
            separators=(",", ":"),
            cls=json_encoder,
            sort_keys=sort_headers,
        ).encode()

    def _build_segments(
        self,
        payload: bytes,
        header: bytes,
        is_payload_detached: bool,
    ) -> list[bytes]:
        """Build the initial header and payload segments."""
        segments: list[bytes] = []
        segments.append(base64url_encode(header))

        if is_payload_detached:
            segments.append(payload)
        else:
            segments.append(base64url_encode(payload))

        return segments

    def _prepare_key(
        self,
        key: AllowedPrivateKeys | PyJWK | str | bytes,
        algorithm_: str,
    ) -> Any:
        """Prepare and validate the signing key."""
        alg_obj = self.get_algorithm_by_name(algorithm_)
        if isinstance(key, PyJWK):
            key = key.key
        key = alg_obj.prepare_key(key)

        key_length_msg = alg_obj.check_key_length(key)
        if key_length_msg:
            if self.options.get("enforce_minimum_key_length", False):
                raise InvalidKeyError(key_length_msg)
            warnings.warn(key_length_msg, InsecureKeyLengthWarning, stacklevel=2)
        return key

    def _sign(
        self,
        signing_input: bytes,
        key: Any,
        algorithm_: str,
    ) -> bytes:
        """Sign the input and return the raw signature bytes."""
        alg_obj = self.get_algorithm_by_name(algorithm_)
        return alg_obj.sign(signing_input, key)

    def decode_complete(
        self,
        jwt: str | bytes,
        key: AllowedPublicKeys | PyJWK | str | bytes = "",
        algorithms: Sequence[str] | None = None,
        options: SigOptions | None = None,
        detached_payload: bytes | None = None,
        **kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Verify the JWS signature and return all decoded parts.

        :returns: Dict with keys ``"payload"``, ``"header"``, ``"signature"``.
        """
        warn_deprecated_kwargs("decode_complete", kwargs)

        merged_options: SigOptions
        if options is None:
            merged_options = self.options
        else:
            merged_options = {**self.options, **options}

        verify_signature = merged_options["verify_signature"]

        if verify_signature and not algorithms and not isinstance(key, PyJWK):
            raise DecodeError(
                'It is required that you pass in a value for the "algorithms" '
                "argument when calling decode()."
            )

        payload, signing_input, header, signature = self._load(jwt)

        self._validate_headers(header)

        if header.get("b64", True) is False:
            if detached_payload is None:
                raise DecodeError(
                    'It is required that you pass in a value for the '
                    '"detached_payload" argument to decode a message having '
                    "the b64 header set to false."
                )
            payload = detached_payload
            signing_input = b".".join([signing_input.rsplit(b".", 1)[0], payload])

        if verify_signature:
            self._verify_signature(signing_input, header, signature, key, algorithms)

        return {
            "payload": payload,
            "header": header,
            "signature": signature,
        }

    def decode(
        self,
        jwt: str | bytes,
        key: AllowedPublicKeys | PyJWK | str | bytes = "",
        algorithms: Sequence[str] | None = None,
        options: SigOptions | None = None,
        detached_payload: bytes | None = None,
        **kwargs: dict[str, Any],
    ) -> Any:
        """Verify the JWS signature and return the raw payload bytes."""
        warn_deprecated_kwargs("decode", kwargs)

        decoded = self.decode_complete(
            jwt, key, algorithms, options, detached_payload=detached_payload
        )
        return decoded["payload"]

    def get_unverified_header(self, jwt: str | bytes) -> dict[str, Any]:
        """Return the JWT header parameters as a dict without verifying the signature.

        Note: The signature is not verified so the header parameters
        should not be fully trusted until signature verification is complete.
        """
        headers = self._load(jwt)[2]
        self._validate_headers(headers)
        return headers

    def _load(self, jwt: str | bytes) -> tuple[bytes, bytes, dict[str, Any], bytes]:
        """Parse a compact JWS token into its constituent parts."""
        if isinstance(jwt, str):
            jwt = jwt.encode("utf-8")

        if not isinstance(jwt, bytes):
            raise DecodeError(f"Invalid token type. Token must be a {bytes}")

        try:
            signing_input, crypto_segment = jwt.rsplit(b".", 1)
            header_segment, payload_segment = signing_input.split(b".", 1)
        except ValueError as err:
            raise DecodeError("Not enough segments") from err

        try:
            header_data = base64url_decode(header_segment)
        except (TypeError, binascii.Error) as err:
            raise DecodeError("Invalid header padding") from err

        try:
            header: dict[str, Any] = json.loads(header_data)
        except ValueError as e:
            raise DecodeError(f"Invalid header string: {e}") from e

        if not isinstance(header, dict):
            raise DecodeError("Invalid header string: must be a json object")

        try:
            payload = base64url_decode(payload_segment)
        except (TypeError, binascii.Error) as err:
            raise DecodeError("Invalid payload padding") from err

        try:
            signature = base64url_decode(crypto_segment)
        except (TypeError, binascii.Error) as err:
            raise DecodeError("Invalid crypto padding") from err

        return (payload, signing_input, header, signature)

    def _verify_signature(
        self,
        signing_input: bytes,
        header: dict[str, Any],
        signature: bytes,
        key: AllowedPublicKeys | PyJWK | str | bytes = "",
        algorithms: Sequence[str] | None = None,
    ) -> None:
        """Verify the JWS signature — raise on failure."""
        if algorithms is None and isinstance(key, PyJWK):
            algorithms = [key.algorithm_name]
        try:
            alg = header["alg"]
        except KeyError:
            raise InvalidAlgorithmError("Algorithm not specified") from None

        if not alg or (algorithms is not None and alg not in algorithms):
            raise InvalidAlgorithmError("The specified alg value is not allowed")

        if isinstance(key, PyJWK):
            alg_obj = key.Algorithm
            prepared_key = key.key
        else:
            try:
                alg_obj = self.get_algorithm_by_name(alg)
            except NotImplementedError as e:
                raise InvalidAlgorithmError("Algorithm not supported") from e
            prepared_key = alg_obj.prepare_key(key)

        key_length_msg = alg_obj.check_key_length(prepared_key)
        if key_length_msg:
            if self.options.get("enforce_minimum_key_length", False):
                raise InvalidKeyError(key_length_msg)
            warnings.warn(key_length_msg, InsecureKeyLengthWarning, stacklevel=4)

        if not alg_obj.verify(signing_input, prepared_key, signature):
            raise InvalidSignatureError("Signature verification failed")

    def _validate_headers(
        self, headers: dict[str, Any], *, encoding: bool = False
    ) -> None:
        """
        Delegate header validation to the registry.

        OCP (D03): all header validation logic lives in registered
        :class:`~jwt.header_validator.BaseHeaderValidator` subclasses.
        Adding a new header type never requires modifying this method.
        """
        self._header_registry.validate(headers, encoding=encoding)


_jws_global_obj = PyJWS()
encode = _jws_global_obj.encode
decode_complete = _jws_global_obj.decode_complete
decode = _jws_global_obj.decode
register_algorithm = _jws_global_obj.register_algorithm
unregister_algorithm = _jws_global_obj.unregister_algorithm
get_algorithm_by_name = _jws_global_obj.get_algorithm_by_name
get_unverified_header = _jws_global_obj.get_unverified_header