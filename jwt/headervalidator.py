"""
jwt/header_validator.py
-----------------------
Header validation strategy classes and registry for PyJWS.

Design rationale
~~~~~~~~~~~~~~~~
Previously ``PyJWS`` contained hardcoded ``_validate_kid`` and
``_validate_crit`` methods called directly from ``_validate_headers``.
Adding a new header type (e.g. ``x5t``, ``jku``) required modifying
``PyJWS`` directly — a violation of the Open-Closed Principle.

This module introduces:

* ``BaseHeaderValidator`` — abstract strategy interface that all concrete
  header validators implement.
* ``KidHeaderValidator`` — validates the ``kid`` (Key ID) header.
* ``CritHeaderValidator`` — validates the ``crit`` (Critical) header.
* ``HeaderValidatorRegistry`` — owns a list of validators and executes
  them in order.  ``PyJWS`` delegates all header validation here.

**OCP**: Adding a new header validator requires only creating a new
subclass of ``BaseHeaderValidator`` and registering it.  ``PyJWS`` is
never touched.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .exceptions import InvalidTokenError


class BaseHeaderValidator(ABC):
    """
    Abstract strategy interface for JWS header validators.

    Each concrete subclass is responsible for validating exactly one
    header parameter.  Validators that do not apply to the current
    header dict should return silently.

    :param encoding: ``True`` when called during token encoding,
                     ``False`` when called during decoding.  Some
                     validators (e.g. ``CritHeaderValidator``) are
                     only active during decoding.
    """

    @abstractmethod
    def validate(self, headers: dict[str, Any], *, encoding: bool = False) -> None:
        """
        Validate the relevant header parameter.

        :param headers: The full JOSE header dict.
        :param encoding: Whether validation is happening during encoding.
        :raises InvalidTokenError: if the header parameter is invalid.
        """


class KidHeaderValidator(BaseHeaderValidator):
    """
    Validates the ``kid`` (Key ID) header parameter.

    The ``kid`` header, if present, must be a string.  This validator
    is active during both encoding and decoding.
    """

    def validate(self, headers: dict[str, Any], *, encoding: bool = False) -> None:
        """Raise ``InvalidTokenError`` if ``kid`` is present but not a string."""
        if "kid" not in headers:
            return
        if not isinstance(headers["kid"], str):
            raise InvalidTokenError("Key ID header parameter must be a string")


class CritHeaderValidator(BaseHeaderValidator):
    """
    Validates the ``crit`` (Critical) header parameter.

    The ``crit`` header lists extension headers that must be understood
    by the recipient.  This validator is only active during decoding
    (``encoding=False``) because the sender constructs ``crit``
    intentionally and does not need to validate it against itself.

    :param supported_extensions: The set of critical extension names
        that this implementation understands.  Defaults to ``{"b64"}``.
    """

    def __init__(
        self, supported_extensions: set[str] | None = None
    ) -> None:
        self._supported = supported_extensions if supported_extensions is not None else {"b64"}

    def validate(self, headers: dict[str, Any], *, encoding: bool = False) -> None:
        """
        Raise ``InvalidTokenError`` if ``crit`` is present and invalid.

        Skipped entirely during encoding.
        """
        if encoding or "crit" not in headers:
            return

        crit = headers["crit"]

        if not isinstance(crit, list) or len(crit) == 0:
            raise InvalidTokenError(
                "Invalid 'crit' header: must be a non-empty list"
            )

        for ext in crit:
            if not isinstance(ext, str):
                raise InvalidTokenError(
                    "Invalid 'crit' header: values must be strings"
                )
            if ext not in self._supported:
                raise InvalidTokenError(
                    f"Unsupported critical extension: {ext}"
                )
            if ext not in headers:
                raise InvalidTokenError(
                    f"Critical extension '{ext}' is missing from headers"
                )


class HeaderValidatorRegistry:
    """
    Manages and executes a collection of :class:`BaseHeaderValidator` instances.

    ``PyJWS`` delegates all header validation to this registry, satisfying
    the Open-Closed Principle: new header types are supported by
    registering a new validator without modifying ``PyJWS``.

    :param validators: Initial list of validators.  If ``None``, the
        default set (``KidHeaderValidator`` + ``CritHeaderValidator``)
        is used.
    """

    def __init__(
        self, validators: list[BaseHeaderValidator] | None = None
    ) -> None:
        if validators is None:
            self._validators: list[BaseHeaderValidator] = [
                KidHeaderValidator(),
                CritHeaderValidator(),
            ]
        else:
            self._validators = list(validators)

    def register(self, validator: BaseHeaderValidator) -> None:
        """
        Add a new validator to the registry.

        :param validator: A :class:`BaseHeaderValidator` instance to add.
        """
        if not isinstance(validator, BaseHeaderValidator):
            raise TypeError("validator must be a BaseHeaderValidator instance")
        self._validators.append(validator)

    def validate(
        self, headers: dict[str, Any], *, encoding: bool = False
    ) -> None:
        """
        Run all registered validators against *headers*.

        :param headers: The full JOSE header dict.
        :param encoding: Whether validation is happening during encoding.
        :raises InvalidTokenError: if any validator raises.
        """
        for validator in self._validators:
            validator.validate(headers, encoding=encoding)