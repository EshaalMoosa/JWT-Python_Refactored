"""
jwt/warnings.py
---------------
Warning classes and shared warning-emission helpers for PyJWT.

Design rationale
~~~~~~~~~~~~~~~~
The original codebase duplicated the same ``warnings.warn`` block in both
``api_jws.py`` and ``api_jwt.py`` for both ``decode_complete()`` and
``decode()`` — four near-identical blocks flagged by pylint as R0801
(duplicate-code).

Centralising the emission logic here satisfies **DRY** and means any future
change to the deprecation message or warning category only needs to be made
in one place.
"""

from __future__ import annotations

import warnings


class RemovedInPyjwt3Warning(DeprecationWarning):
    """Issued for features that will be removed in PyJWT 3."""


class InsecureKeyLengthWarning(UserWarning):
    """Issued when a key is shorter than the recommended minimum length."""


def warn_deprecated_kwargs(method_name: str, kwargs: dict) -> None:
    """
    Emit a ``RemovedInPyjwt3Warning`` if unexpected *kwargs* were passed.

    Centralises the duplicate deprecation-warning blocks that previously
    appeared in both ``PyJWS`` and ``PyJWT`` for ``decode()`` and
    ``decode_complete()``.

    :param method_name: The name of the calling method, e.g. ``"decode"``.
    :param kwargs: The unexpected keyword arguments received by the caller.
    """
    if kwargs:
        warnings.warn(
            f"passing additional kwargs to {method_name}() is deprecated "
            "and will be removed in pyjwt version 3. "
            f"Unsupported kwargs: {tuple(kwargs.keys())}",
            RemovedInPyjwt3Warning,
            # stacklevel=3 accounts for: caller → decode/decode_complete → here
            stacklevel=3,
        )
