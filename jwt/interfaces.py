"""
jwt/interfaces.py
-----------------
Abstract base classes (interfaces) for PyJWT's internal contracts.

Design rationale
~~~~~~~~~~~~~~~~
Previously, ``PyJWT`` depended directly on the concrete ``PyJWS`` class
(a Dependency-Inversion violation), and the ``Algorithm`` ABC forced every
subclass — including ``NoneAlgorithm`` — to implement JWK serialization
even when it makes no sense (an Interface-Segregation violation).

This module introduces two clean interfaces:

* ``JWSBackend``      — the contract that ``PyJWT`` requires from its signing
                        back-end.  ``PyJWS`` will implement this; anything
                        else can too (e.g. a test double).

* ``JWKSerializable`` — an optional mixin for algorithms that are capable of
                        JWK serialization / deserialization.  Algorithms that
                        cannot (``NoneAlgorithm``) simply do not inherit it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence




class JWSBackend(ABC):
    """
    Contract that ``PyJWT`` depends on for JWS-level operations.

    ``PyJWT`` must only call methods defined here, never reach into
    concrete ``PyJWS`` internals.  This satisfies the Dependency-Inversion
    Principle: the high-level policy module (``api_jwt``) depends on an
    abstraction, not on a concrete low-level module (``api_jws``).
    """

    @abstractmethod
    def encode(
        self,
        payload: bytes,
        key: Any,
        algorithm: str | None,
        headers: dict[str, Any] | None,
        json_encoder: type | None,
        sort_headers: bool,
    ) -> str:
        """
        Sign ``payload`` and return a compact JWS token string.

        :param payload: Raw bytes to sign (already serialised by the caller).
        :param key: Signing key in whatever form the backend accepts.
        :param algorithm: JWA algorithm identifier, e.g. ``"RS256"``.
        :param headers: Extra JOSE header fields to merge in.
        :param json_encoder: Optional custom ``json.JSONEncoder`` subclass.
        :param sort_headers: Whether to sort header keys before encoding.
        :returns: Compact JWS serialisation (three dot-separated Base64URL
                  segments).
        """

    @abstractmethod
    def decode_complete(
        self,
        jwt: str | bytes,
        key: Any,
        algorithms: Sequence[str] | None,
        options: dict[str, Any],
        detached_payload: bytes | None,
    ) -> dict[str, Any]:
        """
        Verify the JWS signature and return all decoded parts.

        :param jwt: Compact JWS token to verify.
        :param key: Verification key.
        :param algorithms: Allowed algorithm identifiers.
        :param options: Backend-level options (e.g. ``verify_signature``).
        :param detached_payload: Pre-supplied payload for detached-content JWS.
        :returns: Dict with keys ``"header"``, ``"payload"``, ``"signature"``.
        """


class JWKSerializable(ABC):
    """
    Optional mixin for ``Algorithm`` subclasses that support JWK I/O.

    Segregating this from the core ``Algorithm`` ABC means that
    ``NoneAlgorithm`` (which cannot meaningfully serialise to JWK) does
    not have to raise ``NotImplementedError`` for two abstract methods —
    satisfying the Interface-Segregation Principle.

    Usage::

        class RSAAlgorithm(Algorithm, JWKSerializable):
            ...

        class NoneAlgorithm(Algorithm):   # no JWKSerializable
            ...
    """

    @staticmethod
    @abstractmethod
    def to_jwk(key_obj: Any, as_dict: bool = False) -> dict | str:
        """
        Serialise *key_obj* to a JWK representation.

        :param key_obj: The key to serialise (type depends on algorithm).
        :param as_dict: If ``True`` return a plain ``dict``; otherwise return
                        a JSON string.
        :returns: JWK as ``dict`` or JSON ``str``.
        """

    @staticmethod
    @abstractmethod
    def from_jwk(jwk: str | dict) -> Any:
        """
        Deserialise a key from a JWK string or dict.

        :param jwk: JWK as a JSON string or already-parsed ``dict``.
        :returns: A key object suitable for use with this algorithm.
        """
