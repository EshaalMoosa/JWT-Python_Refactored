"""
jwt/exceptions.py
-----------------
Exception hierarchy for PyJWT.

All exceptions inherit from :class:`PyJWTError` so callers can catch
the entire family with a single ``except PyJWTError`` clause.
"""

from __future__ import annotations


class PyJWTError(Exception):
    """Base class for all PyJWT exceptions."""


class InvalidTokenError(PyJWTError):
    """Base exception when ``decode()`` fails on a token."""


class DecodeError(InvalidTokenError):
    """Raised when a token cannot be decoded because it failed validation."""


class InvalidSignatureError(DecodeError):
    """Raised when a token's signature doesn't match the one provided as part of the token."""


class ExpiredSignatureError(InvalidTokenError):
    """Raised when a token's ``exp`` claim indicates that it has expired."""


class InvalidAudienceError(InvalidTokenError):
    """Raised when a token's ``aud`` claim does not match one of the expected audience values."""


class InvalidIssuerError(InvalidTokenError):
    """Raised when a token's ``iss`` claim does not match the expected issuer."""


class InvalidIssuedAtError(InvalidTokenError):
    """Raised when a token's ``iat`` claim is non-numeric."""


class ImmatureSignatureError(InvalidTokenError):
    """Raised when a token's ``nbf`` or ``iat`` claims represent a time in the future."""


class InvalidKeyError(PyJWTError):
    """Raised when the specified key is not in the proper format."""


class InvalidAlgorithmError(InvalidTokenError):
    """Raised when the specified algorithm is not recognized by PyJWT."""


class MissingRequiredClaimError(InvalidTokenError):
    """Raised when a claim that is required to be present is not contained in the claimset."""

    def __init__(self, claim: str) -> None:
        self.claim = claim

    def __str__(self) -> str:
        return f'Token is missing the "{self.claim}" claim'


class PyJWKError(PyJWTError):
    """Base class for JWK-related errors."""


class MissingCryptographyError(PyJWKError):
    """Raised if the algorithm requires ``cryptography`` to be installed and it is not available."""


class PyJWKSetError(PyJWTError):
    """Raised when a JWK Set cannot be parsed or contains no usable keys."""


class PyJWKClientError(PyJWTError):
    """Raised when the JWKS client encounters an error."""


class PyJWKClientConnectionError(PyJWKClientError):
    """Raised when the JWKS client cannot connect to the JWKS endpoint."""


class InvalidSubjectError(InvalidTokenError):
    """Raised when a token's ``sub`` claim is not a string or doesn't match the expected subject."""


class InvalidJTIError(InvalidTokenError):
    """Raised when a token's ``jti`` claim is not a string."""