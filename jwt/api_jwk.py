"""
jwt/api_jwk.py
--------------
JSON Web Key (JWK) and JWK Set parsing utilities.

Provides :class:`PyJWK` for loading individual keys from JWK dicts or JSON
strings, and :class:`PyJWKSet` for loading a full JWK Set.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

from .algorithms import get_default_algorithms, has_crypto, requires_cryptography
from .exceptions import (
    InvalidKeyError,
    MissingCryptographyError,
    PyJWKError,
    PyJWKSetError,
    PyJWTError,
)
from .types import JWKDict


class PyJWK:
    """
    Represents a single JSON Web Key.

    Previously ``__init__`` was doing multiple responsibilities with large
    if/else blocks to resolve algorithms and load keys.  After refactoring,
    all logic is extracted into focused private methods and ``__init__`` only
    initialises the instance and delegates to those methods.
    """

    def __init__(self, jwk_data: JWKDict, algorithm: str | None = None) -> None:
        self._jwk_data = jwk_data

        kty = self._jwk_data.get("kty", None)
        if not kty:
            raise InvalidKeyError(f"kty is not found: {self._jwk_data}")

        if not algorithm and isinstance(self._jwk_data, dict):
            algorithm = self._jwk_data.get("alg", None)

        if not algorithm:
            algorithm = self._resolve_algorithm(kty)

        if not has_crypto and algorithm in requires_cryptography:
            raise MissingCryptographyError(
                f"{algorithm} requires 'cryptography' to be installed."
            )

        self.algorithm_name = algorithm
        self._load_key(algorithm)

    def _resolve_algorithm(self, kty: str) -> str:
        """Determine the algorithm based on key type and curve."""
        crv = self._jwk_data.get("crv", None)

        if kty == "EC":
            return self._resolve_ec_algorithm(crv)
        if kty == "RSA":
            return "RS256"
        if kty == "oct":
            return "HS256"
        if kty == "OKP":
            return self._resolve_okp_algorithm(crv)
        raise InvalidKeyError(f"Unsupported kty: {kty}")

    def _resolve_ec_algorithm(self, crv: str | None) -> str:
        """Determine the EC algorithm based on curve."""
        if crv == "P-256" or not crv:
            return "ES256"
        if crv == "P-384":
            return "ES384"
        if crv == "P-521":
            return "ES512"
        if crv == "secp256k1":
            return "ES256K"
        raise InvalidKeyError(f"Unsupported crv: {crv}")

    def _resolve_okp_algorithm(self, crv: str | None) -> str:
        """Determine the OKP algorithm based on curve."""
        if not crv:
            raise InvalidKeyError(f"crv is not found: {self._jwk_data}")
        if crv == "Ed25519":
            return "EdDSA"
        raise InvalidKeyError(f"Unsupported crv: {crv}")

    def _load_key(self, algorithm: str) -> None:
        """Load the cryptographic key for the given algorithm."""
        try:
            self.Algorithm = get_default_algorithms()[algorithm]
        except KeyError:
            raise PyJWKError(
                f"Unable to find an algorithm for key: {self._jwk_data}",
            ) from None
        self.key = self.Algorithm.from_jwk(self._jwk_data)

    @staticmethod
    def from_dict(obj: JWKDict, algorithm: str | None = None) -> PyJWK:
        """Create a :class:`PyJWK` from a JSON-like dictionary.

        :param obj: The JWK data as a dictionary.
        :param algorithm: The key algorithm. If not specified, the key's
                          ``alg`` field will be used.
        :rtype: PyJWK
        """
        return PyJWK(obj, algorithm)

    @staticmethod
    def from_json(data: str, algorithm: None = None) -> PyJWK:
        """Create a :class:`PyJWK` from a JSON string.

        Implicitly calls :meth:`PyJWK.from_dict`.

        :param data: The JWK data as a JSON string.
        :param algorithm: The key algorithm. If not specified, the key's
                          ``alg`` field will be used.
        :rtype: PyJWK
        """
        obj = json.loads(data)
        return PyJWK.from_dict(obj, algorithm)

    @property
    def key_type(self) -> str | None:
        """The ``kty`` property from the JWK."""
        return self._jwk_data.get("kty", None)

    @property
    def key_id(self) -> str | None:
        """The ``kid`` property from the JWK."""
        return self._jwk_data.get("kid", None)

    @property
    def public_key_use(self) -> str | None:
        """The ``use`` property from the JWK."""
        return self._jwk_data.get("use", None)


class PyJWKSet:
    """Represents a JSON Web Key Set (JWKS) — a collection of :class:`PyJWK` objects."""

    def __init__(self, keys: list[JWKDict]) -> None:
        self.keys: list[PyJWK] = []

        if not keys:
            raise PyJWKSetError("The JWK Set did not contain any keys")

        if not isinstance(keys, list):
            raise PyJWKSetError("Invalid JWK Set value")

        for key in keys:
            try:
                self.keys.append(PyJWK(key))
            except PyJWTError as error:
                if isinstance(error, MissingCryptographyError):
                    raise error
                continue  # skip unusable keys

        if len(self.keys) == 0:
            raise PyJWKSetError(
                "The JWK Set did not contain any usable keys. "
                "Perhaps 'cryptography' is not installed?"
            )

    @staticmethod
    def from_dict(obj: dict[str, Any]) -> PyJWKSet:
        """Create a :class:`PyJWKSet` from a parsed JWKS dictionary."""
        keys = obj.get("keys", [])
        return PyJWKSet(keys)

    @staticmethod
    def from_json(data: str) -> PyJWKSet:
        """Create a :class:`PyJWKSet` from a JSON string."""
        obj = json.loads(data)
        return PyJWKSet.from_dict(obj)

    def __getitem__(self, kid: str) -> PyJWK:
        """Return the key matching *kid*, or raise :exc:`KeyError`."""
        for key in self.keys:
            if key.key_id == kid:
                return key
        raise KeyError(f"keyset has no key for kid: {kid}")

    def __iter__(self) -> Iterator[PyJWK]:
        """Iterate over all keys in the set."""
        return iter(self.keys)


class PyJWTSetWithTimestamp:
    """Wraps a :class:`PyJWKSet` with a monotonic timestamp for cache expiry."""

    def __init__(self, jwk_set: PyJWKSet):
        self.jwk_set = jwk_set
        self.timestamp = time.monotonic()

    def get_jwk_set(self) -> PyJWKSet:
        """Return the wrapped JWK Set."""
        return self.jwk_set

    def get_timestamp(self) -> float:
        """Return the monotonic timestamp recorded at construction."""
        return self.timestamp